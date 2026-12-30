from pathlib import Path
import csv,json,numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score,average_precision_score
D=Path(__file__).resolve().parent
views=['clean','blur','noise','motion'];methods=['MSP','Drop','B1','B2','B3','B4','F4']
R=2000
def load(k):
    with np.load(D/(k+'.npz')) as f:return {n:f[n] for n in f.files}
def write(file,rows):
    with (D/(file+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(name,col):
    vals=col[1:];good=vals[np.isfinite(vals)]
    a,b=np.quantile(good,[.025,.975]) if len(good)>=.95*R else (np.nan,np.nan)
    return {name:col[0],name+'_lo':a,name+'_hi':b,name+'_valid':len(good)}
def ratio(x,y):
    return np.divide(x,y,out=np.full(x.shape,np.nan),where=y>0)
def metrics(order,s,y,w):
    if not len(order):return np.full((2,len(w)),np.nan)
    end=np.flatnonzero(np.r_[np.diff(s[order])!=0, True])
    count=w[:,order]
    total=np.cumsum(count,axis=1,dtype=np.int32)[:,end]
    tp=np.cumsum(count*y[order],axis=1,dtype=np.int32)[:,end]
    neg=total-tp;diff=np.diff(tp,axis=1,prepend=np.int32(0))
    below2=2*(neg[:,[-1]]-neg)+np.diff(neg,axis=1,prepend=np.int32(0))
    au=ratio((diff*below2).sum(1),2*tp[:,-1]*neg[:,-1])
    ap=ratio((diff*tp/np.maximum(total,1)).sum(1),tp[:,-1])
    return np.array([au,ap])
def select(order,w,k):
    count=w[:,order]
    before=np.cumsum(count,axis=1,dtype=np.int32)-count
    return np.minimum(count,np.maximum(k[:,None]-before,0))
def process(s,y,g,w):
    o=np.argsort(-s,kind='stable');st=o[g[o]];fl=o[~g[o]]
    blocks=[]; idx=[]
    for i in range(0,len(w),160):
        a=w[i:i+160]
        n=a.sum(1,dtype=np.int32);k=(n+9)//10
        ns=a[:,g].sum(1,dtype=np.int32)
        cap=(2*k*ns+n)//np.maximum(2*n,1)
        de=a[:,y].sum(1);ds=a[:,g&y].sum(1)
        u=select(o,a,k);v=select(st,a,cap);t=select(fl,a,k-cap)
        assert np.all(u.sum(1)==k) and np.all(v.sum(1)==cap) and np.all(t.sum(1)==k-cap)
        if i==0:idx=[o[:k[0]],np.r_[st[:cap[0]],fl[:k[0]-cap[0]]]]
        ge=(u*y[o]).sum(1);gs=(u*(g&y)[o]).sum(1)
        ps=(v*y[st]).sum(1);pe=ps+(t*y[fl]).sum(1)
        blocks.append(np.vstack([metrics(o,s,y,a),metrics(st,s,y,a),ratio(ge,de),ratio(gs,ds),ratio(pe,de),ratio(ps,ds)]))
    z=np.concatenate(blocks,axis=1)
    for i,b in [(0,np.ones(len(y),bool)),(2,g)]:
        if len(np.unique(y[b]))==2:
            assert abs(z[i,0]-roc_auc_score(y[b],s[b]))<1e-10
            assert abs(z[i+1,0]-average_precision_score(y[b],s[b]))<1e-10
    return z,idx
def run():
    sources=[r for r in csv.DictReader(open(D/'sources.csv')) if r['decision']=='keep']
    N=len(sources);truth=np.array([int(r['label']) for r in sources])
    rng=np.random.default_rng(61337)
    weights=np.ones((R+1,N),np.uint8)
    for i in range(R):weights[i+1]=np.bincount(rng.integers(0,N,N),minlength=N)
    assert (weights.sum(1)==N).all()
    ranking=[];review=[];tests=[];dif=[];allcases=[];groups=[];coverage=[];metrics_by={};members={}
    for arch in 'AB':
        for view in views:
            d=load(arch+'_'+view);z=d['logits'].astype(float)
            pred=z.argmax(1);conf=softmax(z,1).max(1);err=pred!=truth
            ma=load(view+'_mask');ok=(ma['area']>.02)&(ma['area']<.98)
            assert np.array_equal(np.flatnonzero(ok&(conf>=.9)),d['idx'])
            print(arch,view,'eligible',len(d['idx']),flush=True)
            for band in [90,99]:
                base=dict(arch=arch,view=view,band=band)
                high=conf>=band/100
                keep=high[d['idx']];ids=d['idx'][keep];y=err[ids];g=d['stable'][keep]
                assert np.array_equal(ids,np.flatnonzero(ok&high))
                n=len(ids);w=weights[:,ids]
                coverage.append(dict(**base,sources=N,mask_pass=ok.sum(),mean_rms=ma['rms'].mean(),above_threshold=high.sum(),excluded_high=(high&~ok).sum(),excluded_errors=(err&high&~ok).sum(),eligible=n,errors=y.sum(),stable=g.sum(),stable_errors=(y&g).sum()))
                rec=[dict(**base,idx=h,source=sources[h]['source'],true=truth[h],pred=pred[h],confidence=conf[h],error=int(y[i]),stable=int(g[i])) for i,h in enumerate(ids)]
                current={}
                for group,mask in [('all',np.ones(n,bool)),('stable',g)]:
                    for b in [0,1]:members[arch,view,band,group,b]=set(ids[mask&(y==b)])
                for method in methods:
                    s=d[method][keep]
                    zt,lists=process(s,y,g,w);current[method]=zt
                    metrics_by[arch,view,band,method]=zt
                    for i,group,mask in [(0,'all',np.ones(n,bool)),(2,'stable',g)]:
                        ranking.append(dict(**base,method=method,group=group,n=mask.sum(),errors=y[mask].sum(),**ci('AUROC',zt[i]),**ci('AP',zt[i+1])))
                    for j,(p,sel) in enumerate(zip(['global','proportional'],lists)):
                        hit=y[sel].sum();st=(y[sel]&g[sel]).sum()
                        review.append(dict(**base,method=method,policy=p,n=n,budget=len(sel),errors=y.sum(),stable_errors=(y&g).sum(),stable_slots=g[sel].sum(),hits=hit,stable_hits=st,precision=hit/max(len(sel),1),**ci('recall',zt[4+2*j]),**ci('stable_recall',zt[5+2*j])))
                        flag=np.zeros(n,int);flag[sel]=1
                        for k,row in enumerate(rec):row[method+'_'+p]=flag[k];row[method]=s[k]
                    if method=='F4':
                        glob,prop=[set(t[y[t]]) for t in lists]
                        groups.append(dict(**base,gained=len(prop-glob),lost=len(glob-prop),stable_gained=int(g[list(prop-glob)].sum()),stable_lost=int(g[list(glob-prop)].sum()),**ci('delta_recall',zt[6]-zt[4]),**ci('delta_stable',zt[7]-zt[5])))
                for method in methods[:-1]:
                    delta=current['F4']-current[method]
                    dif.append(dict(**base,comparison='F4-'+method,**ci('AUROC',delta[0]),**ci('AP',delta[1]),**ci('stable_AUROC',delta[2]),**ci('stable_AP',delta[3])))
                allcases.extend(rec)
    for k,v in [('coverage',coverage),('ranking',ranking),('review',review),('paired',dif),('tradeoff',groups),('decisions',allcases)]:write(k,v)
    macro=[]
    for arch in 'AB':
        def avg(method):return np.mean([metrics_by[arch,v,90,method] for v in views[1:]],axis=0)
        for method in methods:
            a=avg(method)
            macro.append(dict(arch=arch,method=method,**{k:v for j,name in enumerate(['AUROC','AP','stable_AUROC','stable_AP','g_recall','g_stable','p_recall','p_stable']) for k,v in ci(name,a[j]).items()}))
        f=avg('F4')
        for h in [1,2,3]:
            group='all' if h==1 else 'stable'
            sets=[[members[arch,v,90,group,b] for v in views[1:]] for b in [0,1]]
            neg,pos=[len(set.union(*arr)) for arr in sets];sm=min(len(s) for arr in sets for s in arr)
            if h<3:comps=[('F4-'+m,(f-avg(m))[2*h-2],0) for m in methods[:-1]]
            else:comps=[('stable recall',f[7]-f[5],0),('overall recall',f[6]-f[4],-.02)]
            for name,u,threshold in comps:
                stats=ci('delta',u)
                lb=np.nanquantile(u[1:],.05/3) if stats['delta_valid']>=.95*R else np.nan
                result='insufficient' if min(neg,pos)<50 or sm<10 or not np.isfinite(lb) else ('pass' if lb>threshold else 'fail')
                tests.append(dict(arch=arch,H=h,comparison=name,unique_error=pos,unique_correct=neg,min_cell=sm,**stats,lower_bound=lb,threshold=threshold,result=result))
    write('macro',macro);write('tests',tests)
    np.savez_compressed(D/'replicates.npz',**{'_'.join(map(str,k)):v for k,v in metrics_by.items()})
    for h in [1,2,3]:
        flags={t['result'] for t in tests if t['H']==h}
        print(h,flags)
if __name__=='__main__':run()
