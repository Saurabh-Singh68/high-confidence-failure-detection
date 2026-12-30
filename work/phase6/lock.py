from pathlib import Path
import json,datetime,hashlib
D=Path(__file__).resolve().parent
def digest(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
def verify():
    cfg=json.loads((D/'lock.json').read_text())
    for n,h in cfg['files'].items():assert digest(D/n)==h,n
if __name__=='__main__':
    files='protocol.md mapping.json cohort.py ../factorial/prepare.py ../factorial/probes.py ../factorial/collect.py ../factorial/head.npz ../phase4/scores.py ../phase4/bank.npz ../phase5/model.py ../phase5/protocol.md ../phase5/frozen.npz ../phase5/freeze.json raw/resnet18-f37072fd.pth raw/lraspp_mobilenet_v3_large-d234d4ea.pth raw/source.json'.split()
    with (D/'lock.json').open('x') as f:json.dump(dict(time=datetime.datetime.now().astimezone().isoformat(),files={n:digest(D/n) for n in files}),f,indent=2)
    verify()
