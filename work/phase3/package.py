from pathlib import Path
import shutil, tempfile, zipfile, subprocess,sys
D=Path(__file__).resolve().parent;out=D.parents[1]/'outputs'
shutil.copyfile(D/'phase3.html',out/'phase3-stability-review.html')
shutil.copyfile(D/'policies.csv',out/'phase3-policies.csv')
z=out/'phase3-stability-review.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
    for a in sorted(D.iterdir()):
        if a.is_file() and a.name!='package.py':f.write(a,a.name)
    f.writestr('requirements.txt','numpy==2.5.5\nscipy==1.18.1\nscikit-learn==1.10.0\n')
with tempfile.TemporaryDirectory(dir=D) as dest:
    with zipfile.ZipFile(z) as f:
        assert f.testzip() is None
        f.extractall(dest)
    for x in ('lock.py','evaluate.py','audit.py','report.py'):
        subprocess.run([sys.executable,x],cwd=dest,check=True,stdout=subprocess.DEVNULL)
    for a in D.iterdir():
        if a.suffix in ('.csv','.json','.html'):assert (Path(dest)/a.name).read_bytes()==a.read_bytes(),a
print('Reproduced all tables and report',z.stat().st_size)
