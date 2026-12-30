"""Apply frozen policies. Only the evaluation functions use error labels."""
from common import *
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve
from scipy.stats import hypergeom,rankdata
import hashlib
rules=json.loads((R/'locked.json').read_text())
assert hashlib.sha256((R/'validation.csv').read_bytes()).hexdigest()==rules['validation_sha256']
allrows=read('test_scores.csv')
assert not set(r['id'] for r in read('validation.csv'))&set(r['id'] for r in allrows)
def get(rows,k):return np.array([float(r[k]) for r in rows])
def shortlist(s,c,g,k):
    a=pick(s,g,k)
    return dict(A=a,B=pick(s,g,k,quota(g,k,rules['B'])),C=pick(c,g,k),
          proportional=pick(s,g,k,quota(g,k,g.mean())),B_balanced=pick(s,g,k,quota(g,k,rules['B_balanced'])))
def auc(z,e):
    p=e.sum()
    if p==0 or p==len(e):return np.nan
    return (rankdata(z)[e].sum()-p*(p+1)/2)/(p*(len(e)-p))
def bounds(x):
    return [float(q) for q in np.nanquantile(x,[.025,.975])]
def gains(selected,y,g):
    return np.array([[sum(y[ix]),sum((y&g)[ix])] for ix in selected.values()])
def simulate(s,c,g,y,k,seed):
    rng=np.random.default_rng(seed);bootstrap=[]
    for _ in range(2000):
        idx=rng.integers(len(g),size=len(g)); gg=g[idx];yy=y[idx]
        selected=shortlist(s[idx],c[idx],gg,k)
        h=gains(selected,yy,gg)
        bootstrap.append((h-h[0])/[yy.sum(),max(1,(yy&gg).sum())])
    return np.asarray(bootstrap)
def strata(s,y,rng):
    u=np.flatnonzero(y);v=np.flatnonzero(~y)
    pos=rng.choice(u,size=(2000,len(u)));neg=rng.choice(v,size=(2000,len(v)))
    idx=np.hstack([pos,neg])
    # Mann-Whitney placements, half credit for ties.
    vals=(rankdata(s[idx],axis=1)[:,:len(u)].sum(1)-len(u)*(len(u)+1)/2)/(len(u)*len(v))
    return bounds(vals)
totals=[];detail=[];rankstats=[];unc=[];calstats=[];fixed=[]
for pi,part in enumerate(['test','test_jpeg']):
    for band in [90,99]:
        rows=[r for r in allrows if r['split']==part and float(r['confidence'])>=band/100]
        g=get(rows,'no_flip').astype(bool);s=get(rows,'M1');n=len(g);k=math.ceil(n/10)
        c=calibrated(s,g,rules['C']);global_cal=calibrated(s,g,rules['global_cal'])
        scores={'A':s,'C':c,'global_cal':global_cal,**{key:get(rows,key) for key in ['MSP','M0','TTA_drop','TTA_MSR39','Trust']}}
        selected=shortlist(s,c,g,k)
        for method,score in scores.items():
            if method not in selected:selected[method]=pick(score,g,k)
        assert np.array_equal(selected['A'],selected['global_cal'])
        assert all(len(t)==k and len(set(t))==k for t in selected.values())
        # Freeze selections before accessing outcomes.
        y=get(rows,'error').astype(bool)
        stable_err=int(sum(g&y));flip_err=int(sum(~g&y))
        common=dict(split=part,cutoff=band)
        flags={m:np.isin(np.arange(n),t) for m,t in selected.items()}
        for i,r in enumerate(rows):
            detail.append(dict(**common,id=r['id'],no_flip=int(g[i]),error=int(y[i]),M1=s[i],calibrated=c[i],
                **{'review_'+m:int(a[i]) for m,a in flags.items()}))
        for m,t in selected.items():
            a=flags['A'];b=flags[m];h=int(y[t].sum());hit=int(sum((g&y)[t]));ng=int(g[t].sum())
            totals.append(dict(**common,policy=m,n=n,budget=k,errors=sum(y),stable_n=sum(g),stable_errors=stable_err,flip_errors=flip_err,
                stable_slots=ng,flip_slots=k-ng,hits=h,stable_hits=hit,flip_hits=h-hit,precision=h/k,recall=h/sum(y),stable_recall=hit/stable_err,
                flip_recall=(h-hit)/flip_err,stable_random_expected=ng*stable_err/sum(g),
                chance_ge_observed=float(hypergeom.sf(hit-1,int(sum(g)),stable_err,ng)),
                entered=sum(b&~a),errors_added=sum(b&~a&y),errors_displaced=sum(a&~b&y)))
        for m,z in scores.items():
            for title,mask in [('All',np.ones(n,bool)),('No flip',g),('Flip',~g)]:
                e=y[mask];v=z[mask]
                assert 0<e.sum()<len(e)
                au=auc(v,e);assert abs(au-roc_auc_score(e,v))<1e-10
                lo,hi=strata(v,e,np.random.default_rng(3001+pi+band)) if m=='A' and title=='No flip' else ('','')
                rankstats.append(dict(**common,score=m,group=title,n=len(e),errors=sum(e),prevalence=e.mean(),auroc=au,ap=average_precision_score(e,v),auc_low=lo,auc_high=hi))
                if m in ['A','C','global_cal']:
                    calstats.append(dict(**common,method=m,group=title,mean_score=v.mean(),error_fraction=e.mean(),brier=np.mean((e-v)**2),log_loss=-np.mean(np.log(np.clip(np.where(e,v,1-v),1e-15,1)))))
            if m in rules['validation_cutoffs']:
                thr=rules['validation_cutoffs'][m];fl=z>=thr;fpr,tpr,_=roc_curve(y,z,drop_intermediate=False)
                fixed.append(dict(**common,method=m,validation_cutoff=thr,reviewed=sum(fl),tpr=fl[y].mean(),fpr=fl[~y].mean(),descriptive_test_ROC_fpr95=fpr[np.flatnonzero(tpr>=.95)[0]]))
        sims=simulate(s,c,g,y,k,1200+pi+band)
        for j,m in enumerate(list(selected)[:5]):
            if m=='A':continue
            a=flags['A'];b=flags[m]
            for col,kind,mask in [(0,'total',y),(1,'stable',y&g)]:
                lo,hi=bounds(sims[:,j,col])
                unc.append(dict(**common,policy=m,recall=kind,delta_vs_A=(b[mask].mean()-a[mask].mean()),low=lo,high=hi))
        print(part,band,'total/zero-flip hits (slots)',[(r['policy'],int(r['hits']),r['stable_hits'],r['stable_slots']) for r in totals if r['split']==part and r['cutoff']==band])
for name,data in [('policies',totals),('image_decisions',detail),('rank_metrics',rankstats),('bootstrap',unc),('calibration',calstats),('thresholds',fixed)]:save(name+'.csv',data)
