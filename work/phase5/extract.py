"""Reconstruct the fixed, pre-Phase-5 inputs without any network training."""
import sys
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parent/'factorial';V=D.parent/'phase4'
sys.path.insert(0,str(V))
from scores import load,compute,read,np,csv,json,threadpool_limits
def run():
    orig=np.load(T/'original.npy')
    head=np.load(T/'head.npz')
    def pen(a):return ((a-head['mean'])/head['scale']).astype(np.float32)
    def logits(a):return pen(a)@head['weight'].T+head['bias']
    with np.load(T/'pets.npz') as p:ids=p['fit'];val=p['val'];truth=p['y'];names=p['names']
    b=load('bank');assert np.array_equal(b['ids'],ids)
    np.savez_compressed(D/'bank.npz',x=pen(orig[ids]),raw=orig[ids],label=truth[ids],z=logits(orig[ids]),ids=ids,names=names[ids],classes=b['classes'])
    np.savez_compressed(D/'allval.npz',x=pen(orig[val]),label=truth[val],z=logits(orig[val]),ids=val,names=names[val])
    previous=read('predictions.csv')
    for part in ['det','val','test','test_jpeg']:
        d=load(part);obs=compute(d,b)
        with np.load(T/(part+'.npz')) as f:
            raw=f['emb']
            assert np.array_equal(f['ids'],d['ids'])
        assert np.allclose(logits(raw),d['z'],atol=5e-5)
        assert np.allclose(pen(raw)/np.linalg.norm(pen(raw),axis=1,keepdims=True),d['full'],atol=1e-6)
        prior={}
        if part.startswith('test'):
            prev=[r for r in previous if r['split']==part]
            assert list(d['names'])==[r['id'] for r in prev]
            prior={'prior_'+key:np.array([float(r[key]) for r in prev]) for key in ['M1','Trust','M1+R-FG','TTA_drop','stable']}
        np.savez_compressed(D/(part+'.npz'),x=pen(raw),raw=raw,label=d['y'],z=d['z'],ids=d['ids'],names=d['names'],
            f4=obs['x']['M1+R-FG'],group=obs['stable'],drop=obs['drop'],**prior)
    print('Existing inputs verified')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
