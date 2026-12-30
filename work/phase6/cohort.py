import numpy as np, pyarrow.parquet as pq, hashlib,json,io,csv,time
from pathlib import Path
from PIL import Image
from scipy.fft import dctn
D=Path(__file__).resolve().parent
def ph(im):
    gray=np.asarray(Image.fromarray(im).convert('L').resize((32,32),Image.Resampling.LANCZOS),float)
    a=dctn(gray)[:8,:8]
    return np.packbits(a>np.median(a)).view('uint64')[0]
def run():
    raw=D/'raw'
    with np.load(D.parent/'factorial'/'pets.npz') as t:x=t['images'];names=t['names']
    classes=np.load(D.parent/'phase5'/'bank.npz')['classes'].tolist()
    mapping=json.loads((D/'mapping.json').read_text())
    target={int(k):classes.index(v) for k,v in mapping.items()}
    source=json.loads((raw/'source.json').read_text())
    src=source['cardData']['dataset_info']['features'][1]['dtype']['class_label']['names']
    (D/'breeds.json').write_text(json.dumps({src[k]:v for k,v in mapping.items()},indent=2))
    phashes=np.empty(120000,np.uint64)
    ids=list(names);seen=set()
    for i,im in enumerate(x):
        phashes[i]=ph(im);seen.add(hashlib.sha256(im).hexdigest())
    imgs=[];labels=[];rows=[]
    for file in sorted(source['siblings'],key=lambda f:f['rfilename']):
        if 'parquet' not in file['rfilename']:continue
        p=raw/Path(file['rfilename']).name
        if not p.exists():print('Awaiting',p.name,flush=True)
        while not p.exists():time.sleep(4)
        assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==file['lfs']['sha256']
        offset=0
        for batch in pq.ParquetFile(p).iter_batches(batch_size=200):
            lab=batch.column('label').to_numpy()
            for j in np.flatnonzero(np.isin(lab,list(target))):
                sid=p.stem+'_'+str(offset+j)
                y=target[lab[j]]
                row=dict(source=sid,breed=classes[y],label=y,decision='decode_error',nearest='',distance='',sha256='',index='')
                rows.append(row)
                try:
                    im=Image.open(io.BytesIO(batch.column('image')[int(j)].as_py()['bytes'])).convert('RGB')
                    im=np.asarray(im.resize((96,96),Image.Resampling.BILINEAR))
                except (OSError,ValueError):continue
                h=hashlib.sha256(im).hexdigest()
                z=ph(im);h0=phashes[:len(ids)]
                dist=np.minimum(np.bitwise_count(h0^z),np.bitwise_count(h0^ph(im[:,::-1])))
                near=int(dist.argmin())
                row.update(sha256=h,nearest=ids[near],distance=int(dist[near]))
                if dist[near]<=6 or h in seen:
                    row['decision']='Oxford' if near<len(x) else 'external'
                    continue
                row.update(decision='keep',index=len(imgs))
                phashes[len(ids)]=z;seen.add(h);ids.append(sid);imgs.append(im);labels.append(y)
            offset+=len(lab)
        print(p.name,len(rows),len(imgs),flush=True)
    with (D/'sources.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    assert len(set(labels))==21
    np.savez(D/'external.npz',images=np.stack(imgs),y=labels,names=ids[len(x):])
if __name__=='__main__':run()
