"""Reconstruct missing validation scores using the original detector fit. Do not tune or change M1."""
from common import *
from scipy.special import softmax,rel_entr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import sys
F=R.parent/'factorial'
def fetch(part):
    with np.load(F/(part+'.npz')) as f:
        z=f['original'].astype(float);allviews=f['logits'].astype(float);keys=list(f['keys'])
        idx=np.arange(len(z));order=np.argsort(-z,axis=1);label=order[:,0];runner=order[:,1]
        mc=f['mc'][:,idx,label]
        ids=f['names'];errors=(label!=f['y']).astype(int)
    singles=[fn+str(i) for fn in ['blur','light','contrast','saturation','neutral','context','left_up','right_down','zoom_out','zoom_in'] for i in range(3)]
    pairs=[f'pair{i}{j}' for i in range(3) for j in range(3)]
    assert keys[:30]==singles
    g=(allviews[:,[keys.index(k) for k in singles+pairs]].argmax(2)==label[:,None]).all(1)
    p=softmax(z,1);c=p[idx,label];margin=z[idx,label]-z[idx,runner]
    t=allviews[:,:30];q=softmax(t,2);mid=(p[:,None]+q)/2
    js=.5*(rel_entr(p[:,None],mid)+rel_entr(q,mid)).sum(2)/np.log(2)
    f=np.stack([(t.argmax(2)!=label[:,None]).astype(float),c[:,None]-q[idx,:,label],js,margin[:,None]-(t[idx,:,label]-t[idx,:,runner])],2)
    pooled=f.reshape(len(z),10,3,4).mean(2).reshape(len(z),-1)
    features=np.c_[c,c-p[idx,runner],margin,-(p*np.log(p+1e-50)).sum(1),mc.mean(0),mc.std(0),pooled]
    return features,errors,g,c,ids
def main(test=False):
    x,y,_,_,dids=fetch('det')
    C=next(t['grid_choice'] for t in json.loads((F/'selection.json').read_text())['tuning'] if t['method']=='M1')
    model=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2500)).fit(x,y)
    x,y,g,c,names=fetch('val')
    assert not set(dids)&set(names)
    risk=model.predict_proba(x)[:,1]
    from sklearn.metrics import roc_auc_score
    print('M1 C',C,'validation',len(y),sum(y),sum(g),sum(y*g),'AUROC',roc_auc_score(y,risk))
    assert abs(roc_auc_score(y,risk)-.7925581395348837)<1e-12
    if not test:
        save('validation.csv',[dict(id=a,error=b,no_flip=int(v),confidence=u,M1=k) for a,b,v,u,k in zip(names,y,g,c,risk)])
        return
    assert (R/'locked.json').exists()
    with (F/'predictions.csv').open() as fd:allrows=list(csv.DictReader(fd))
    out=[]
    for part in ['test','test_jpeg']:
        x,y,g,c,ids=fetch(part)
        assert not set(ids)&(set(dids)|set(names))
        original=[r for r in allrows if r['split']==part]
        assert list(ids)==[r['id'] for r in original]
        diff=np.max(abs(model.predict_proba(x)[:,1]-[float(r['M1']) for r in original]))
        print(part,len(ids),'max replay difference',diff)
        assert diff<1e-10
        for r,v,e,q in zip(original,g,y,c):
            assert v==bool(int(r['no_flip'])) and e==int(r['error']) and abs(q-float(r['confidence']))<1e-12
            out.append({k:r[k] for k in 'split id error no_flip confidence M1 MSP M0 TTA_drop TTA_MSR39 Trust'.split()})
    save('test_scores.csv',out)
if __name__=='__main__':
    with threadpool_limits(limits=1):main('--verify-test' in sys.argv)
