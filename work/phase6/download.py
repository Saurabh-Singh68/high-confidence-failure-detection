from pathlib import Path
import requests,hashlib,json,concurrent.futures,time
D=Path(__file__).resolve().parent
dest=D/'raw';dest.mkdir(exist_ok=True)
repo='giacomov/tsinghua_dogs'
rev='2a466a14f36e7f911de32713734f52c1c35f9765'
def get(url):
    r=requests.get(url,timeout=60);r.raise_for_status();return r.json()
a=get(f'https://huggingface.co/api/datasets/{repo}/revision/{rev}?blobs=true')
assert a['sha']==rev
(dest/'source.json').write_text(json.dumps(a))
def fetch(info):
    url,path,sha=info
    dst=dest/path
    if dst.exists() and hashlib.sha256(dst.read_bytes()).hexdigest().startswith(sha):return
    for i in range(5):
        try:
            with requests.get(url,stream=True,timeout=120) as r:
                r.raise_for_status()
                h=hashlib.sha256()
                with dst.with_suffix('.tmp').open('wb') as f:
                    for b in r.iter_content(1024*1024):h.update(b);f.write(b)
                assert h.hexdigest().startswith(sha),(sha,h.hexdigest())
                dst.with_suffix('.tmp').replace(dst)
                print(path, dst.stat().st_size,flush=True);return
        except Exception as e:print(str(e)[:140],flush=True);time.sleep(3+i)
    raise ValueError(path)
jobs=[('https://download.pytorch.org/models/resnet18-f37072fd.pth','resnet18-f37072fd.pth','f37072fd')]
for x in a['siblings']:
    if 'parquet' in x['rfilename']:
        p=x['rfilename']
        jobs.append((f'https://huggingface.co/datasets/{repo}/resolve/{rev}/{p}',Path(p).name,x['lfs']['sha256']))
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,jobs))
