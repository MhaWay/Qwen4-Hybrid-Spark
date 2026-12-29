#!/usr/bin/env bash
# Ubuntu host. Append a single authenticated read-only share, never force root.
set -euo pipefail
[[ $(id -u) == 0 ]] || { echo "Run with sudo"; exit 1; }
id mhaway >/dev/null
# Require a directly connected private network toward the known Windows workstation.
read -r nic addr net < <(python3 - <<'PY'
import ipaddress as ip,json,subprocess
def query(*args):
    return json.loads(subprocess.check_output(['ip','-j','-4',*args]))
peer='192.168.50.88'
r=query('route','get',peer)[0]
if 'gateway' in r: raise SystemExit('Workstation is not directly connected')
dev=r['dev']
for a in query('addr','show','dev',dev)[0]['addr_info']:
    if a['local']!=r['prefsrc']: continue
    n=ip.ip_network(a['local']+'/'+str(a['prefixlen']),strict=False)
    if n.prefixlen<24 or ip.ip_address(peer) not in n: raise SystemExit('Unexpected LAN mask')
    print(dev,a['local'],n)
    break
PY
)
echo "Spark $addr on $nic; LAN $net"
if ! command -v smbd >/dev/null || ! command -v smbclient >/dev/null; then
    apt-get update
    apt-get install -y samba smbclient
fi
conf=/etc/samba/smb.conf
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -p "$conf" "$work/config"
if grep -qiE '^[[:space:]]*\[root\]' "$conf"; then
    grep -Fxq '# Spark LAN Root v1' "$conf" || { echo "Existing Root share, unchanged"; exit 1; }
    sed -i '/^# Spark LAN Root v1$/,/^# End Spark LAN Root$/d' "$work/config"
fi
cat >>"$work/config" <<EOF

# Spark LAN Root v1
[Root]
    path = /
    browseable = yes
    read only = yes
    guest ok = no
    valid users = mhaway
    admin users =
    write list =
    force user =
    smb encrypt = required
    hosts allow = $net
    hosts deny = ALL
    follow symlinks = no
    wide links = no
    veto files = /.ssh/.gnupg/.aws/.kube/.docker/.env/.env.*/proc/sys/dev/run/
# End Spark LAN Root
EOF
testparm -s "$work/config" >/dev/null
echo "Samba password for mhaway (use a separate password)"
if ! pdbedit -L -u mhaway >/dev/null 2>&1; then
    smbpasswd -a mhaway
else
    echo "Keeping existing Samba password"
fi
backup="$conf.before-spark-$(date +%Y%m%d-%H%M%S)"
cp -p "$conf" "$backup"
echo "Backup: $backup"
install -m 0644 "$work/config" "$conf"
if ! (systemctl enable --now smbd && systemctl reload smbd); then
    cp -p "$backup" "$conf"
    systemctl reload smbd || true
    exit 1
fi
if command -v ufw >/dev/null && LC_ALL=C ufw status | grep -q '^Status: active'; then
    ufw allow in on "$nic" from "$net" to "$addr" port 445 proto tcp
fi
printf 'Windows: \\\\%s\\Root   user: mhaway\n' "$addr"
echo "Verify with the Samba password"
smbclient "//$addr/Root" -U mhaway --client-protection=encrypt -c 'cd home/mhaway; ls zonos-test*'
