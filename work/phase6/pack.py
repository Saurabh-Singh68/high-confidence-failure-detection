from stats import D,methods,views,load,np,json
from lock import digest
from pathlib import Path
import tempfile,subprocess,sys,shutil,hashlib,zipfile,html.parser
O=D.parents[1]/'outputs';O.mkdir(exist_ok=True)
def compact(dst):
    for v in views:
        mask=load(v+'_mask')
        np.savez_compressed(dst/(v+'_mask.npz'),area=mask['area'],rms=mask['rms'])
        for a in 'AB':
            n=a+'_'+v;d=load(n)
            np.savez_compressed(dst/(n+'.npz'),**{k:d[k] for k in methods+['idx','logits','stable']})
    keys='coverage ranking review paired tradeoff decisions macro tests'.split()
    for n in keys:shutil.copyfile(D/(n+'.csv'),dst/(n+'.csv'))
    for f in 'README.md references.md protocol.md mapping.json breeds.json audit.json runtime.json parity.json lock.json trained.json sources.csv stats.py replay.py requirements.txt Phase6.html'.split():
        shutil.copyfile(D/f,dst/f)
    (dst/'classes.json').write_text(json.dumps(dict(enumerate(np.load(D.parent/'phase5/bank.npz')['classes'].tolist())),indent=2))
    expected=dict(inputs={p.name:digest(p) for p in [*dst.glob('*.npz'),dst/'sources.csv',dst/'stats.py']},outputs={k+'.csv':digest(dst/(k+'.csv')) for k in keys})
    (dst/'expected.json').write_text(json.dumps(expected,indent=2))
def archive(dir,name):
    paths=sorted(p for p in dir.rglob('*') if p.is_file())
    (dir/'manifest.sha256').write_text(''.join(digest(p)+'  '+p.relative_to(dir).as_posix()+'\n' for p in paths))
    path=O/name
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths+[dir/'manifest.sha256']:z.write(p,p.relative_to(dir.parent).as_posix())
    with zipfile.ZipFile(path) as z:assert z.testzip() is None
    print(name,path.stat().st_size,flush=True)
if __name__=='__main__':
    subprocess.run([sys.executable,str(D/'report.py')],check=True)
    page=(D/'Phase6.html').read_text(encoding='utf8')
    parser=html.parser.HTMLParser()
    parser.feed(page)
    parser.close()
    assert page.count('<table>')==26 and page.count('</table>')==26 and page.count('<details>')==16
    for n in ['Phase6.html','tests.csv','tradeoff.csv','coverage.csv','protocol.md','macro.csv']:
        shutil.copyfile(D/n,O/(n if n.endswith('html') else 'Phase6_'+n))
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        dst=Path(tmp)/'Phase6';dst.mkdir()
        compact(dst)
        replay=subprocess.run([sys.executable,str(dst/'replay.py')],capture_output=True,text=True)
        if replay.returncode:raise ValueError(replay.stderr)
        (dst/'verified_replay.txt').write_text(replay.stdout)
        print(replay.stdout[-290:])
        archive(dst,'Phase6_replay.zip')
        root=Path(tmp)/'work';root.mkdir()
        others=['phase5/model.py','phase5/protocol.md','phase5/freeze.json','phase5/frozen.npz','phase4/scores.py','phase4/bank.npz','factorial/prepare.py','factorial/head.npz','factorial/probes.py','factorial/collect.py']
        items=[p for p in D.iterdir() if p.suffix in ['.json','.py','.txt','.md']]+[D/'raw/source.json']+[D/'B'/p for p in ['grid.csv','freeze.json','crossfit.csv','frozen.npz','head.npz','support.npz']]+[D.parent/k for k in others]
        for p in items:
            dst=root/p.relative_to(D.parent);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
        archive(root,'Phase6_source.zip')
