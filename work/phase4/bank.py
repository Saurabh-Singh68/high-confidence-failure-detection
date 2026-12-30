"""Prepare matched unit-vector banks and queries with the existing frozen network."""
import sys,hashlib,csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
F=D.parent/'factorial'
sys.path.insert(0,str(F))
from probes import W,torch,np,math,jpeg,encoder,encode
from scipy.special import softmax
from threadpoolctl import threadpool_limits
def build():
    torch.set_num_threads(4)
    def digest():return [hashlib.sha256((F/f).read_bytes()).hexdigest() for f in (W,'head.npz')]
    hashes=digest()
    net=encoder().requires_grad_(False)
    with np.load(F/'pets.npz') as f:data={k:f[k] for k in f.files}
    head=np.load(F/'head.npz'); orig=np.load(F/'original.npy')
    def std(x):return ((x-head['mean'])/head['scale']).astype(np.float32)
    def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
    def logits(emb):return std(emb)@head['weight'].T+head['bias']
    ref=data['fit']
    assert len(set(np.concatenate([data[k] for k in ['fit','det','val','test']])))==sum(len(data[k]) for k in ['fit','det','val','test'])
    assert np.bincount(data['y'][ref],minlength=37).min()>=5
    def fg(ids,j=False):
        vs=[]
        for block in np.array_split(ids,math.ceil(len(ids)/96)):
            x=data['images'][block]
            if j:x=np.stack([jpeg(a) for a in x])
            b=torch.tensor(x).float()/255
            m=torch.tensor(data['mask'][block])[...,None]
            a=torch.where(m,b,.5)
            assert torch.equal(a[m[...,0]],b[m[...,0]])
            vs.append(encode(net,a).numpy())
        return np.concatenate(vs)
    mapping={int(r['label'])-1:r['id'].rsplit('_',1)[0] for r in csv.DictReader(open(F/'splits.csv'))}
    valids={};log={}
    for part in ['bank','det','val','test','test_jpeg']:
        if part=='bank':
            ids=ref;h=orig[ids];b=fg(ids)
            extras=dict(classes=[mapping[i] for i in range(37)])
        else:
            with np.load(F/(part+'.npz')) as d:
                ids=d['ids'];h=d['emb'];b=fg(ids,part=='test_jpeg')
                assert set(ids)<=set(data[part.split('_')[0]]) and not set(ref)&set(ids)
                assert np.array_equal(data['names'][ids],d['names']) and np.array_equal(data['y'][ids],d['y'])
                z=d['original'];keys=list(d['keys']);v=d['logits']
                vf=v[:,keys.index('neutral2')]
                for view,u,target in [('full',h,z),('foreground',b,vf)]:
                    p=logits(u)
                    diff=float(np.max(abs(softmax(p.astype(float),1)-softmax(target.astype(float),1))))
                    changes=int(sum(p.argmax(1)!=target.argmax(1)))
                    log[part+'_'+view]=dict(n=len(ids),maximum_probability_difference=diff,changed_top_labels=changes)
                    print(part,view,len(ids),diff,changes,flush=True)
                    assert diff<1e-4 and not changes
                # Preserve existing M1 and baseline inputs.
                extras=dict(z=z,mc=d['mc'],v=v,keys=d['keys'])
        np.savez_compressed(D/(part+'.npz'),ids=ids,names=data['names'][ids],y=data['y'][ids],full=unit(std(h)),fg=unit(std(b)),**extras)
    assert digest()==hashes
    log['weight_hashes_before_and_after']=hashes
    log['class_counts']=np.bincount(data['y'][ref]).tolist()
    (D/'extraction.json').write_text(json.dumps(log,indent=2))
    with open(F/'predictions.csv') as f:prior=list(csv.DictReader(f))
    with open(D/'prior.csv','w',newline='') as f:
        fields=['split','id','M0','M1','Trust','TTA_drop','error','no_flip']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(prior)
if __name__=='__main__':
    with threadpool_limits(limits=1):build()
