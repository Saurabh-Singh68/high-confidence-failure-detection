"""Fit on detector photos, tune on clean validation, then score paired test photos."""
from pathlib import Path
import numpy as np, csv, json, warnings
from scipy.special import softmax,rel_entr
from scipy.stats import rankdata,norm
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from probes import FAMILIES,R
warnings.filterwarnings('ignore',category=FutureWarning)

def csvout(name,rows):
    with (R/name).open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def reference():
    if (R/'pets.npz').exists():
        with np.load(R/'pets.npz') as d:
            ids=d['fit'];y=d['y'][ids];x=d['images'][ids,::6,::6].mean(3).reshape(len(ids),-1)/255
        h=np.load(R/'original.npy')[ids]
        np.savez_compressed(R/'reference.npz',x=x,y=y,h=h)
    else:
        with np.load(R/'reference.npz') as f:
            x,y,h=f['x'],f['y'],f['h']
    pca=PCA(32,svd_solver='full').fit(x)
    scale=StandardScaler().fit(pca.transform(x))
    z=scale.transform(pca.transform(x))
    refs=[]
    for k in range(37):
        a=h[y==k]; nn=NearestNeighbors(n_neighbors=11).fit(a)
        rad=nn.kneighbors(a)[0][:,-1]; trust=NearestNeighbors(n_neighbors=1).fit(a[rad<=np.quantile(rad,.9)])
        v=z[y==k]
        refs.append((trust,PCA(12,svd_solver='full').fit(x[y==k]),v.mean(0),
                     np.linalg.inv(.8*np.cov(v,rowvar=False)+.2*np.eye(32)),NearestNeighbors(n_neighbors=5).fit(v)))
    return pca,scale,refs

def class_features(d,pred,ref):
    pca,scale,refs=ref
    x=d['small'].reshape(len(pred),-1);z=scale.transform(pca.transform(x))
    all_d=[]
    for trust,local,mu,inv,nn in refs:
        r=np.mean((x-local.inverse_transform(local.transform(x)))**2,1)
        v=z-mu;near=nn.kneighbors(z)[0]
        all_d.append(np.c_[trust.kneighbors(d['emb'])[0][:,0],r,np.linalg.norm(v,axis=1),
                             np.sqrt(((v@inv)*v).sum(1)),near[:,0],near.mean(1)])
    a=np.stack(all_d,1);ix=np.arange(len(x)); own=a[ix,pred].copy();a[ix,pred]=np.inf;other=a.min(1)
    delta=np.log(own+1e-9)-np.log(other+1e-9)
    return delta[:,0],np.c_[own[:,1:],other[:,1:],(own-other)[:,1:],delta[:,1]]

def extract(part,ref):
    with np.load(R/(part+'.npz')) as f:d={k:f[k] for k in f.files}
    z=d['original'].astype(float);n=len(z);ix=np.arange(n)
    order=np.argsort(-z,axis=1);pred=order[:,0];rival=order[:,1];e=(pred!=d['y']).astype(int)
    p=softmax(z,1);conf=p[ix,pred];margin=z[ix,pred]-z[ix,rival]
    raw=d['logits'].astype(float); keys=list(d['keys']); pp=softmax(raw,2)
    orig=p[:,None,:]; mid=(pp+orig)*.5
    js=.5*(rel_entr(orig,mid)+rel_entr(pp,mid)).sum(2)/np.log(2)
    flips=(raw.argmax(2)!=pred[:,None]).astype(float)
    drop=conf[:,None]-pp[ix,:,pred]
    margin_drop=margin[:,None]-(raw[ix,:,pred]-raw[ix,:,rival])
    KL=rel_entr(orig,pp).sum(2)
    mc=d['mc'][:,ix,pred]
    m0=np.c_[conf,conf-p[ix,rival],margin,-(p*np.log(p+1e-50)).sum(1),mc.mean(0),mc.std(0)]
    trust,geom=class_features(d,pred,ref)
    features=np.stack([flips,drop,js,margin_drop],2)
    single=features[:,:30].reshape(n,10,3,4)
    pooled=single.mean(2).reshape(n,-1)
    # Keep main effects resolved by strength. Means do not need repeating.
    m1s=np.c_[m0,single.reshape(n,-1)]
    def grid(prefix):
        return features[:,[keys.index(f'{prefix}{i}{j}') for i in range(3) for j in range(3)]].reshape(n,3,3,4)
    pair=grid('pair');control=grid('control')
    # Restore the signed interaction for original class probability and logit margin.
    dif=single[:,0,:,None,:]+single[:,1,None,:,:]-pair
    inter=dif[:,:,:,[1,3]]
    def details(v):return np.c_[v.reshape(n,-1),np.abs(v).reshape(n,-1)]
    joint=pair[:,:,:,[1,3]]
    bg=keys.index('background_only');fg=keys.index('neutral2')
    diagnostic=np.c_[pp[ix,bg,pred],pp[ix,fg,pred],js[:,bg],flips[:,bg]]
    m2=np.c_[m1s,details(inter)]
    inputs={'M0':m0,'M1':np.c_[m0,pooled],'M1_strength':m1s,'M2':m2,
            'M1_equal_calls':np.c_[m1s,details(control[:,:,:,[1,3]])],
            'Raw_joint':np.c_[m1s,details(joint)],
            'Matched_levels':np.c_[m1s,details(inter[:,range(3),range(3)])],
            'M2_background':np.c_[m2,diagnostic],
            'PCA_residual':np.c_[m0,geom],'M2_PCA_background':np.c_[m2,geom,diagnostic],
            'Flip_drop':np.c_[m0,single[:,:,:,:2].reshape(n,-1)],
            'Flip_drop_JSD':np.c_[m0,single[:,:,:,:3].reshape(n,-1)]}
    views=30
    ranked=np.take_along_axis(np.concatenate([z[:,None,:],raw[:,:views]],1),order[:,None,:5],axis=2)
    inputs['Bahat_MLP']=ranked.reshape(n,-1)
    centered=z-z.mean(1,keepdims=True)
    scores={'MSP':1-conf,'Trust':trust,'KL_mirror':KL[:,keys.index('mirror')],
            'TTA_drop':drop[:,:views].mean(1),'TTA_JSD':js[:,:views].mean(1),
            'pNorm1':-centered.max(1)/np.abs(centered).sum(1)}
    for count in (30,39):
        cols=list(range(30))
        if count==39: cols.extend(keys.index(f'pair{i}{j}') for i in range(3) for j in range(3))
        mean_prob=(p+pp[:,cols].sum(1))/(count+1)
        scores['TTA_MSR'+str(count)]=1-mean_prob.max(1)
        scores['TTA_fixed'+str(count)]=1-mean_prob[ix,pred]
    stable=(flips[:,:30].sum(1)+pair[:,:,:,0].sum((1,2)))==0
    exact=(d['rms'][:,[keys.index(f'pair{i}{j}') for i in range(3) for j in range(3)]]-
           d['rms'][:,[keys.index(f'control{i}{j}') for i in range(3) for j in range(3)]])
    summary=dict(total=int(d['count']),accuracy=float(d['accuracy']),high=n,errors=int(e.sum()),
        zero_zoom=int((d['rms'][:,keys.index('zoom_in2')]<1e-5).sum()),
        rms_max_gap=float(abs(exact).max()),rms_unmatched=int((abs(exact)>1e-5).sum()))
    curves=[]
    for k,key in enumerate(keys):
        for err in [0,1]:
            keep=e==err
            if keep.any():
                row=dict(split=part,probe=str(key),error=err,N=int(keep.sum()))
                for col,v in zip(['flip_rate','confidence_drop','JSD_bits','margin_drop','RMS'],[flips,drop,js,margin_drop,d['rms']]):
                    row[col]=float(v[keep,k].mean())
                curves.append(row)
    return dict(e=e,x=inputs,s=scores,conf=conf,stable=stable,summary=summary,curves=curves,
                ids=d['names'],pred=pred,true=d['y'],js=js[:,:30].mean(1))

def auc(y,s):return float(roc_auc_score(y,s)) if len(np.unique(y))>1 else None
def stats(y,s):
    n=len(y);k=int(np.ceil(.10*n));a=auc(y,s)
    hits=int(y[np.argsort(-s,kind='stable')[:k]].sum())
    return dict(n=n,errors=int(y.sum()),AUROC=a,AP=float(average_precision_score(y,s)) if a!=None else None,
                reviews=k,hits=hits,recall=hits/int(y.sum()) if y.sum() else None)

def delta(y,a,b,seed=819):
    # Paired U-statistic placements with half credit for ties.
    def placements(s):
        u=s[y==1];v=s[y==0];g=np.sign(u[:,None]-v[None,:])*.5+.5
        return g.mean(1),g.mean(0)
    if min(y.sum(),len(y)-y.sum())<2:return {}
    pos,neg=placements(a);x,z=placements(b)
    diff=float((pos-x).mean());se=np.sqrt((pos-x).var(ddof=1)/len(pos)+(neg-z).var(ddof=1)/len(neg))
    p=float(2*norm.sf(abs(diff/se))) if se>0 else None
    rng=np.random.default_rng(seed);u=np.where(y==1)[0];v=np.where(y==0)[0];ds=[]
    for _ in range(2000):
        idx=np.r_[rng.choice(u,len(u)),rng.choice(v,len(v))]
        ds.append((rankdata(a[idx])[:len(u)].sum()-rankdata(b[idx])[:len(u)].sum())/(len(u)*len(v)))
    return dict(delta=diff,low=float(np.quantile(ds,.025)),high=float(np.quantile(ds,.975)),p=p)

def main():
    ref=reference()
    train=extract('det',ref); val=extract('val',ref)
    chosen={}; learning=[]
    for name,f in train['x'].items():
        models=[]
        for c in [.01,.1,1.]:
            est=MLPClassifier(hidden_layer_sizes=(32,),random_state=771,max_iter=200,alpha=1/c*.01) if name=='Bahat_MLP' else LogisticRegression(C=c,max_iter=2500)
            model=make_pipeline(StandardScaler(),est).fit(f,train['e'])
            score=model.predict_proba(val['x'][name])[:,1]
            models.append((auc(val['e'],score),model,c,score))
        _,chosen[name],reg,val['s'][name]=max(models,key=lambda v:v[0])
        learning.append(dict(method=name,grid_choice=reg))
    baselines=['M0','M1','M1_strength','PCA_residual','Bahat_MLP','MSP','Trust','KL_mirror','TTA_drop','TTA_JSD','pNorm1']
    baselines+=['TTA_MSR30','TTA_MSR39','TTA_fixed30','TTA_fixed39']
    best=max(baselines,key=lambda k:auc(val['e'],val['s'][k]))
    (R/'selection.json').write_text(json.dumps(dict(best=best,tuning=learning),indent=2))
    rows=[];tests=[];info={};curves=[];examples=[]
    for part in ['val','test','test_jpeg']:
        d=val if part=='val' else extract(part,ref)
        for name,m in chosen.items():d['s'][name]=m.predict_proba(d['x'][name])[:,1]
        info[part]=d['summary'];curves.extend(d['curves']);e=d['e']
        for group,mask in [('90',d['conf']>=0),('99',d['conf']>=.99),('stable',d['stable'])]:
            for k,s in d['s'].items():rows.append(dict(split=part,subset=group,method=k,**stats(e[mask],s[mask])))
        if part=='val':continue
        for i in range(len(e)):
            examples.append(dict(split=part,id=d['ids'][i],prediction=d['pred'][i]+1,label=d['true'][i]+1,confidence=d['conf'][i],
                no_flip=int(d['stable'][i]),mean_JSD=d['js'][i],error=e[i],**{k:s[i] for k,s in d['s'].items()}))
        for a,b in dict.fromkeys([('M2','M1_strength'),('M2','M1_equal_calls'),('M2','Raw_joint'),('M1_strength','M1'),('M1','M0'),
                                    ('M2',best),('M2','Matched_levels'),('M2','TTA_MSR39'),('M2','MSP'),('M2_background','M2'),('M2_PCA_background','M2'),('Flip_drop_JSD','Flip_drop')]):
            tests.append(dict(split=part,A=a,B=b,**delta(e,d['s'][a],d['s'][b])))
    for fname,r in [('metrics.csv',rows),('comparisons.csv',tests),('predictions.csv',examples),('responses.csv',curves)]:csvout(fname,r)
    (R/'counts.json').write_text(json.dumps(info,indent=2))
    print(best,info,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
