import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, call
import looped as l


class LoopTests(unittest.TestCase):
    def test_payload(self):
        spec = json.dumps(dict(method="dflash",model="DFlash2",kv_cache_dtype="bf16",num_speculative_tokens=7))
        args = ["--middleware","qwen_guard.QwenGuard","--speculative-config",spec,
                "--block-size","2304","--kv-cache-dtype","nvfp4",
                "--reasoning-effort-map",'{"none":"off"}',"--max-model-len","1048576"]
        old = dict(Config=dict(Cmd=args,Env=[]),Id="old",HostConfig={})
        for d in (2,3):
            cfg = l.payload(old,"candidate",d)
            self.assertIn(f"VLLM_LOOPED_NUM_PASSES={d}",cfg["Env"])
            self.assertIn(spec,cfg["Cmd"])
            self.assertIn("1048576",cfg["Cmd"])
            self.assertNotIn("--hf-overrides",args)
            self.assertNotIn("--hf-overrides",cfg["Cmd"])
            self.assertIn("SPARK_LOOP_NATIVE=1",cfg["Env"])
        with self.assertRaises(RuntimeError): l.payload(old,"candidate",4)

    def test_patch_rejects_drift(self):
        with self.assertRaises(RuntimeError): l.patch("def forward(): pass")

    def test_create_guard(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(l,"payload",return_value={}), patch.object(l,"cmd",side_effect=["1.45",'{"Id":"test"}',""]):
            self.assertEqual(l.create({},"image",2,"socket",Path(tmp)),"test")
            guard = (Path(tmp)/"qwen_guard/qwen_guard.py").read_text()
            self.assertIn("depth = 2",guard)

    def test_rollback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(l,"create",return_value="new"), patch.object(l,"bench",return_value={"median_tps":90}), patch.object(l,"stop"), patch.object(l,"start") as start, patch.object(l,"cmd",return_value=""), patch.object(l.subprocess,"run") as run, patch.object(l.signal,"signal"):
            with self.assertRaisesRegex(RuntimeError,"adapter load"):
                l.rollout({"Id":"base"},"image","sock",tmp,2,False,Path(tmp)/"stats")
            self.assertEqual(start.call_args_list,[call("new"),call("base")])
            run.assert_called_with(["docker","rm","-f","new"])

    def test_compare(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(l,"create",side_effect=["three","two"]), patch.object(l,"bench",side_effect=[{"median_tps":100},{"median_tps":60},{"median_tps":80}]), patch.object(l,"stop"), patch.object(l,"start") as start, patch.object(l,"cmd",return_value="SPARK_LOOP_READY_T3 SPARK_LOOP_READY_T2"), patch.object(l.g,"smoke"):
            path = Path(tmp)/"stats"
            l.rollout({"Id":"base"},"image","sock",tmp,2,True,path)
            self.assertEqual(start.call_args_list,[call("three"),call("two")])
            stats = json.loads(path.read_text())
            self.assertEqual(stats["T2"]["speed_change_pct"],-20)
            self.assertEqual(stats["T2"]["same_tokens_time_change_pct"],25)

    def test_stream(self):
        import io
        stream = io.BytesIO(b'data: {"choices":[{"delta":{"reasoning":"xyz"}}]}\n'
                            b'data: {"choices":[{"delta":{"content":"yes"},"finish_reason":"stop"}]}\n'
                            b'data: {"choices":[],"usage":{"completion_tokens":11,"completion_tokens_details":{"reasoning_tokens":8}}}\n'
                            b'data: [DONE]\n')
        with patch.object(l.g.http,"open",return_value=stream), patch.object(l.time,"monotonic",side_effect=[0,1,1.5,2]):
            row = l.measure("test","high",32)
            self.assertEqual(row["reasoning_tokens"],8)
            self.assertEqual(row["ttft"],1)
            self.assertEqual(row["decode_tps"],20)
            self.assertEqual(row["seconds"],2)

    def test_native_registry(self):
        from unittest.mock import Mock
        import os
        src = "def register():\n    if True:\n        _register_qwen4_vllm_config_maps()\n"
        registry = Mock()
        scope = dict(os=os, ModelRegistry=registry, _register_qwen4_vllm_config_maps=Mock())
        exec(l.patch_registry(src), scope)
        for enabled in ("0","1"):
            with patch.dict(os.environ, SPARK_LOOP_NATIVE=enabled):
                scope["register"]()
            self.assertEqual(registry.register_model.call_count,int(enabled))
        registry.register_model.assert_called_once_with(
            "Qwen4MoeForConditionalGeneration",
            "vllm_looped_qwen38.modeling_looped_qwen4_exp:LoopedQwen4MoeForConditionalGeneration")
