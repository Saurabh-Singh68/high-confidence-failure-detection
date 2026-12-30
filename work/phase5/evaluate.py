from model import *
from sklearn.metrics import average_precision_score
import math
B=2000
pairs=[('P3','F4'),('P3','B4'),('P3','B3'),('P3','B3-HC'),('P3','B1'),('P3','B2'),('P3','Drop'),('P1','B1'),('P2','B1'),('P2','P1'),('B4','B1'),('B3','MSP'),('F4','B4'),('F4','B3'),('F4','B2'),('F4','B1'),('F4','Drop')]
def ci(z):return np.nanquantile(z,[.025,.975]).tolist()
def field(names,data):
    r={}
    for j,name in enumerate(names):
        r[name]=data[0,j];r[name+'_lo'],r[name+'_hi']=ci(data[1:,j])
    return r
def weights(y,strat,seed):
    rng=np.random.default_rng(seed)
    # Multiplicities of each original row. Repeated copies keep the same tie order.
    a=np.ones((B+1,len(y)),np.int16)
    for group in [y,~y] if strat else [np.ones(len(y),bool)]:
        n=int(group.sum());a[1:,group]=rng.multinomial(n,np.ones(n)/n,size=B)
    return a
def rankmetric(v,y,count):
    order=np.argsort(-v,kind='stable')
    ends=np.flatnonzero(np.r_[np.diff(v[order])!=0,True])
    a=count[:,order];positive=np.cumsum(a*y[order],axis=1,dtype=np.int32)[:,ends]
    total=np.cumsum(a,axis=1,dtype=np.int32)[:,ends]
    neg=total-positive
    posmass=np.diff(positive,axis=1,prepend=0)
    below=neg[:,[-1]]-neg+.5*np.diff(neg,axis=1,prepend=0)
    au=(posmass*below).sum(1)/(y.sum()*(~y).sum())
    ap=(posmass*positive/np.maximum(1,total)).sum(1)/y.sum()
    assert abs(au[0]-roc_auc_score(y,v))<1e-11 and abs(ap[0]-average_precision_score(y,v))<1e-11
    return np.c_[au,ap]
def select(ordered,cnt,k):
    a=cnt[:,ordered]
    end=np.cumsum(a,axis=1,dtype=np.int32)
    return np.minimum(a,np.maximum(0,k[:,None]-(end-a)))
def lists(s,y,g,cnt):
    # No outcomes are used to rank or allocate slots.
    order=np.argsort(-s,kind='stable')
    n=len(s);k=(n+9)//10
    target=np.full(len(cnt),k)
    ns=cnt[:,g].sum(1)
    cap=np.minimum(ns,np.maximum(target-n+ns,np.floor(.5+k*ns/n).astype(int)))
    glob=select(order,cnt,target)
    sg=order[g[order]];fg=order[~g[order]]
    ss=select(sg,cnt,cap);ff=select(fg,cnt,target-cap)
    assert np.all(glob.sum(1)==k) and np.all(ss.sum(1)+ff.sum(1)==k)
    ge=(glob*y[order]).sum(1);gs=(glob*(g&y)[order]).sum(1)
    hs=(ss*y[sg]).sum(1);he=hs+(ff*y[fg]).sum(1)
    de=cnt[:,y].sum(1);ds=cnt[:,g&y].sum(1).astype(float);ds[ds==0]=np.nan
    idx=order[:k];pidx=np.r_[sg[:cap[0]],fg[:k-cap[0]]]
    return np.argsort(order)+1,{'global':(idx,np.c_[ge/de,gs/ds]),'proportional':(pidx,np.c_[he/de,hs/ds])}
def run():
    data=read('scores.csv');ranking=[];review=[];comparisons=[];changes=[];cases=[];decisions=[]
    for h,part in enumerate(['test','test_jpeg']):
        for band in [90,99]:
            base=dict(split=part,band=band)
            a=[r for r in data if r['split']==part and float(r['confidence'])>=band/100]
            g=np.array([int(r['stable']) for r in a],bool)
            y=np.array([int(r['error']) for r in a],bool)
            scores={m:np.array([float(r[m]) for r in a]) for m in METHODS}
            n=len(a);k=(n+9)//10;seed=5000+100*h+band
            for sub,mask in [('all',np.ones(n,bool)),('stable',g)]:
                e=y[mask];cnt=weights(e,True,seed+int(sub=='stable'));metrics={}
                for m,v in scores.items():
                    mm=rankmetric(v[mask],e,cnt)
                    metrics[m]=mm
                    ranking.append(dict(**base,group=sub,method=m,n=len(e),errors=int(e.sum()),distinct_scores=len(np.unique(v[mask])),**field(['AUROC','AP'],mm)))
                for m,b in pairs:
                    comparisons.append(dict(**base,group=sub,A=m,B=b,**field(['AUROC','AP'],metrics[m]-metrics[b])))
            cnt=weights(y,False,seed+2)
            ranks={};selections={};flags={}
            for m,v in scores.items():
                ranks[m],selections[m]=lists(v,y,g,cnt)
                for policy,(ids,arr) in selections[m].items():
                    flags[m,policy]=np.isin(np.arange(n),ids)
                    hit=int(y[ids].sum());st=int((y&g)[ids].sum())
                    review.append(dict(**base,method=m,policy=policy,n=n,budget=k,errors=int(y.sum()),stable_n=int(g.sum()),stable_errors=int((g&y).sum()),stable_slots=int(g[ids].sum()),hits=hit,stable_hits=st,precision=hit/k,**field(['recall','stable_recall'],arr)))
                changes.append(dict(**base,policy='policy effect',A=m+'_proportional',B=m+'_global',**field(['recall','stable_recall'],selections[m]['proportional'][1]-selections[m]['global'][1])))
            for m,b in pairs:
                for policy in ['global','proportional']:
                    changes.append(dict(**base,policy=policy,A=m,B=b,**field(['recall','stable_recall'],selections[m][policy][1]-selections[b][policy][1])))
            for i,r in enumerate(a):
                rec=dict(**base,id=r['id'],error=int(y[i]),stable=int(g[i]),**{m+'_'+p:int(v[i]) for (m,p),v in flags.items()})
                decisions.append(rec)
                if g[i] and y[i]:cases.append(dict(**rec,n=n,budget=k,**{'rank_'+m:int(v[i]) for m,v in ranks.items()}))
            print(part,band,[(m,*[str(int(y[idx].sum()))+'/'+str(int((y&g)[idx].sum())) for idx,arr in p.values()]) for m,p in selections.items()],flush=True)
    for f,items in [('ranking',ranking),('review',review),('paired_ranking',comparisons),('paired_review',changes),('cases',cases),('decisions',decisions)]:save(f+'.csv',items)
if __name__=='__main__':run()
