from pathlib import Path
import json,csv,warnings,hashlib,sys
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax,expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent
LINEAR=['B1','B4','P1','P2','F4','P3']
METHODS=['B1','B2','B3','B4','P1','P2','P3','F4','B3-HC','MSP','Drop']
def read(filename):
    with (D/filename).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(filename,rows):
    with (D/filename).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(name):
    with np.load(D/(name+'.npz')) as f:return {k:f[k] for k in f.files}
def build():
    b=load('bank')
    correct=b['label']==b['z'].argmax(1)
    x=b['x'][correct].astype(float);mu=x.mean(0)
    _,_,vt=np.linalg.svd(x-mu,full_matrices=False)
    k=min(512,x.shape[1]-128);basis=vt[k:].T
    assert k==384 and np.bincount(b['label'][correct]).min()>=5
    raw=b['raw'].astype(float);dense=np.zeros(len(raw),bool)
    for j in range(37):
        ids=np.where(b['label']==j)[0];a=raw[ids]
        rad=np.sort(cdist(a,a),axis=1)[:,10]
        dense[ids]=rad<=np.quantile(rad,.9)
    return dict(mean=mu,basis=basis,ref=x,ref_res=(x-mu)@basis,ref_class=b['label'][correct],raw=raw[dense],dense_class=b['label'][dense])
def features(d,b):
    p=softmax(d['z'].astype(float),1);pred=p.argmax(1)
    x=d['x'].astype(float);res=(x-b['mean'])@b['basis']
    nr=np.empty(len(x));nf=nr.copy()
    for j in np.unique(pred):
        sub=pred==j;ref=b['ref_class']==j
        for target,a,h in [(nr,res,'ref_res'),(nf,x,'ref')]:
            target[sub]=np.partition(cdist(a[sub],b[h][ref]),4,axis=1)[:,4]
    f=dict(conf=p.max(1),absolute=nf,residual=nr,pred=pred)
    if 'f4' in d:
        distances=np.stack([cdist(d['raw'],b['raw'][b['dense_class']==j]).min(1) for j in range(37)],1)
        own=distances[np.arange(len(x)),pred]
        distances[np.arange(len(x)),pred]=np.inf
        trust=np.log(own+1e-9)-np.log(distances.min(1)+1e-9)
        m=d['f4'][:,:46]
        f.update(trust=trust,inputs=dict(B1=m,B4=np.c_[m,trust],P1=np.c_[m,nf],P2=np.c_[m,nr],F4=d['f4'],P3=np.c_[d['f4'],nf,nr]))
    return f
def terms(cal_m,cal_r,ms,rs):
    sm=np.searchsorted(np.sort(cal_m),ms,side='right')/len(cal_m)
    sr=1-np.searchsorted(np.sort(cal_r),rs,side='right')/len(cal_r)
    return -np.log(np.maximum(sm,1e-12)),-np.log(np.maximum(sr,1e-12))
def tune(name,f,y,rows,arrays):
    ws=[]
    for seed in range(5):
        for half,(fit,hold) in enumerate(StratifiedKFold(2,shuffle=True,random_state=seed).split(f['conf'],y)):
            good=fit[~y[fit]]
            a,b=terms(f['conf'][good],f['residual'][good],f['conf'],f['residual'])
            auc,w=max((roc_auc_score(y[fit],(w*a+(1-w)*b)[fit]),float(w)) for w in np.arange(21)/20)
            rows.append(dict(method=name,seed=seed,half=half,tune=len(fit),correct_for_cdf=len(good),heldout=len(hold),weight=w,
                             tune_auc=auc,heldout_auc=roc_auc_score(y[hold],(w*a+(1-w)*b)[hold])))
            ws.append(w)
    arrays[name+'_m']=f['conf'][~y];arrays[name+'_r']=f['residual'][~y]
    arrays[name+'_w']=np.mean(ws)
    return float(np.mean(ws))
def fit():
    b=build()
    tr=load('det');va=load('val');allv=load('allval')
    assert set(va['ids'])<=set(allv['ids'])
    f=features(tr,b);v=features(va,b);u=features(allv,b)
    yt=f['pred']!=tr['label'];yv=v['pred']!=va['label'];ya=u['pred']!=allv['label']
    grid=[];rows=[];choices={};candidates=[]
    for m in LINEAR:
        x=f['inputs'][m];scale=StandardScaler().fit(x);opts=[]
        for c in [.01,.1,1.]:
            lr=LogisticRegression(C=c,max_iter=2500).fit(scale.transform(x),yt.astype(int))
            assert max(lr.n_iter_)<2500
            score=lr.predict_proba(scale.transform(v['inputs'][m]))[:,1]
            a=roc_auc_score(yv,score)
            grid.append(dict(method=m,C=c,features=x.shape[1],clean_validation_auc=a))
            opts.append((a,lr,c))
        a,lr,c=max(opts,key=lambda item:item[0])
        b[m+'_mean']=scale.mean_;b[m+'_sd']=scale.scale_;b[m+'_coef']=lr.coef_[0];b[m+'_bias']=lr.intercept_[0]
        choices[m]=dict(C=c,validation_auc=a)
        candidates.append((a,-x.shape[1],m))
    frozen=max(candidates,key=lambda x:(round(x[0],12),x[1]))[2]
    for m,vv,yy in [('B3',u,ya),('B3-HC',v,yv)]:
        choices[m]=dict(w=tune(m,vv,yy,rows,b),n=len(yy),correct=int(sum(~yy)))
    save('crossfit.csv',rows);save('grid.csv',grid)
    np.savez_compressed(D/'frozen.npz',**b)
    info=dict(choices=choices,candidate=frozen,policies=['global','proportional'],classifier_correct_reference_size=len(b['ref']),basis_rank=384,k=5,
        confidence_cutoffs=[.90,.99],review_fraction=.10,sha256=hashlib.sha256((D/'frozen.npz').read_bytes()).hexdigest())
    (D/'freeze.json').write_text(json.dumps(info,indent=2));print(info)
def score(d,b):
    f=features(d,b)
    out={'B2':f['trust'],'MSP':1-f['conf'],'Drop':d['drop']}
    for m in LINEAR:
        z=(f['inputs'][m]-b[m+'_mean'])/b[m+'_sd']
        out[m]=expit(z@b[m+'_coef']+b[m+'_bias'])
    for m in ['B3','B3-HC']:
        a,r=terms(b[m+'_m'],b[m+'_r'],f['conf'],f['residual'])
        out[m]=b[m+'_w']*a+(1-b[m+'_w'])*r
    return f,out
def test():
    lock=json.loads((D/'freeze.json').read_text())
    assert lock['sha256']==hashlib.sha256((D/'frozen.npz').read_bytes()).hexdigest()
    b=load('frozen');rows=[]
    for part in ['test','test_jpeg']:
        d=load(part);f,s=score(d,b)
        for m,key in [('B1','M1'),('B2','Trust'),('F4','M1+R-FG'),('Drop','TTA_drop')]:
            diff=float(max(abs(s[m]-d['prior_'+key])));print(part,m,diff)
            assert diff<1e-5
        assert np.array_equal(d['group'],d['prior_stable'])
        for i,name in enumerate(d['names']):
            rows.append(dict(split=part,id=name,confidence=f['conf'][i],stable=int(d['group'][i]),error=int(f['pred'][i]!=d['label'][i]),
                       absolute=f['absolute'][i],residual=f['residual'][i],**{m:s[m][i] for m in METHODS}))
    save('scores.csv',rows)
if __name__=='__main__':
    warnings.simplefilter('ignore',FutureWarning)
    with threadpool_limits(limits=1):
        if sys.argv[1]=='fit':fit()
        elif sys.argv[1]=='test':test()
        else:raise ValueError('use fit or test')
