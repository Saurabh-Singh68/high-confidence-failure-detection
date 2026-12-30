from pathlib import Path
import tempfile,subprocess,sys,shutil,hashlib,json
D=Path(__file__).resolve().parent
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir=D) as work:
        t=Path(work)
        expected=json.loads((D/'expected.json').read_text())
        for k,v in expected['inputs'].items():
            assert digest(D/k)==v,k
            shutil.copyfile(D/k,t/k)
        subprocess.run([sys.executable,str(t/'stats.py')],check=True,cwd=t)
        checks={f:digest(t/f)==v==digest(D/f) for f,v in expected['outputs'].items()}
        print(checks)
        assert all(checks.values())
        print('All statistical tables match.')
