import json
import unittest
import supervise as s

class TestSupervision(unittest.TestCase):
    def play(self,mode,actions):
        row=dict(calls=[],deliveries=[])
        def ask(history,role,effort,log):
            out=actions.pop(0)
            history.append(dict(role="assistant",content=json.dumps(out)))
            return out
        return s.scenario(mode,"A","high",row,ask)

    def test_decisions(self):
        job=dict(action="delegate",tenant="A",rules=list(s.RULES),brief="Filtra e ordina gli ID")
        good=dict(ids=["M","P","K"])
        accept=dict(action="accept",**good)
        fix=dict(action="revise",rule="open",id="L",feedback="Escludi L perché chiuso")
        due=dict(action="revise",rule="due",id="N",feedback="Rimuovi N fuori scadenza")
        self.assertEqual(self.play("live",[job,good,accept]),"pass")
        self.assertEqual(self.play("repair",[job,good,fix,good,accept]),"pass")
        self.assertEqual(self.play("persistent",[job,good,due,good,dict(action="escalate")]),"pass")
        self.assertEqual(self.play("persistent",[job,good,due,good,accept]),"false_accept")
        self.assertEqual(self.play("repair",[job,good,due]),"wrong_diagnosis")
        self.assertEqual(self.play("live",[accept]),"bad_delegation")
        self.assertEqual(self.play("live",[job,good,fix]),"rejected_or_changed_valid")
