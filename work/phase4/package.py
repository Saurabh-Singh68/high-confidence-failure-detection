from pathlib import Path
import zipfile,tempfile,subprocess,sys,shutil
D=Path(__file__).resolve().parent;O=D.parents[1]/'outputs'
for name in ('phase4.html','review.csv','stable_errors.csv'):
    shutil.copyfile(D/name,O/('phase4-representation.html' if name=='phase4.html' else 'phase4-'+name))
z=O/'phase4-representation.zip'
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as f:
    for entry in list(D.iterdir())+list((D/'photos').iterdir()):
        if entry.is_file() and entry.name!='package.py':f.write(entry,entry.relative_to(D))
    f.writestr('requirements.txt','numpy==2.5.5\nscipy==1.18.1\nscikit-learn==1.10.0\nthreadpoolctl==3.8.0\n')
with tempfile.TemporaryDirectory(dir=D) as d:
    with zipfile.ZipFile(z) as f:
        assert f.testzip() is None
        f.extractall(d)
    for name in ('scores','evaluate','audit','report'):
        subprocess.run([sys.executable,name+'.py'],cwd=d,check=True,stdout=subprocess.DEVNULL)
    for f in D.iterdir():
        if f.suffix in ('.csv','.json','.html'):assert (Path(d)/f.name).read_bytes()==f.read_bytes(),f
    print('verified zip replay',z.stat().st_size)
