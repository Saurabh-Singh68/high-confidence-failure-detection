from scores import *
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
METHODS=['M0','M1','Trust','TTA_drop','R','M1+R','M1+R-FG']
POL=METHODS+['Proportional','B']
PAIRS=[(u,b) for u in ['R','M1+R','M1+R-FG'] for b in ['M1','Trust','TTA_drop']]+[('M1+R-FG','M1+R')]
B=2000
def choose(scores,g,k):
    order={m:np.argsort(-a,kind='stable') for m,a in scores.items()}
    sel={m:idx[:k] for m,idx in order.items()}
    ids=order['M1'];stable=ids[g[ids]];flip=ids[~g[ids]]
    for key,f in [('Proportional',g.mean()),('B',4/17)]:
        h=min(len(stable),max(k-len(flip),math.floor(k*f+.5)))
        sel[key]=np.r_[stable[:h],flip[:k-h]]
    return sel,order
def rank_boot(s,y,seed):
    rng=np.random.default_rng(seed)
    p=np.flatnonzero(y);q=np.flatnonzero(~y)
    out={m:[] for m in s}
    for _ in range(B//100):
        idx=np.c_[rng.choice(p,(100,len(p))),rng.choice(q,(100,len(q)))]
        for m,v in s.items():
            z=v[idx]
            a=(rankdata(z,axis=1)[:,:len(p)].sum(1)-len(p)*(len(p)+1)/2)/(len(p)*len(q))
            # Precision at the end of each score tie, weighted by positive mass.
            ix=np.argsort(-z,axis=1,kind='stable')
            ordered=np.take_along_axis(z,ix,axis=1)
            e=ix<len(p)
            end=np.c_[ordered[:,:-1]!=ordered[:,1:],np.ones(len(z),bool)]
            tp=e.cumsum(1)
            counts=np.maximum.accumulate(np.where(end,tp,0),axis=1)
            ap=((counts-np.c_[np.zeros(len(z)),counts[:,:-1]])*tp/np.arange(1,z.shape[1]+1)).sum(1)/len(p)
            out[m].append(np.c_[a,ap])
    return {m:np.vstack(v) for m,v in out.items()}
def review_boot(s,g,y,k,seed):
    rng=np.random.default_rng(seed)
    out={m:[] for m in POL}
    for _ in range(B):
        ix=rng.integers(len(g),size=len(g))
        gg=g[ix];ee=y[ix];se=gg&ee
        p,_=choose({m:v[ix] for m,v in s.items()},gg,k)
        for m,sub in p.items():
            out[m].append([ee[sub].sum()/ee.sum(),se[sub].sum()/se.sum() if se.any() else np.nan])
    return {m:np.array(vals) for m,vals in out.items()}
def interval(v):return np.nanquantile(v,[.025,.975]).tolist()
def row(base,method,stats,draw,cols):
    r=dict(**base,method=method)
    for j,col in enumerate(cols):
        r[col]=stats[j];r[col+'_lo'],r[col+'_hi']=interval(draw[:,j])
    return r
def run():
    data=read('predictions.csv')
    perf=[];review=[];paired=[];cases=[];support=[];decision=[]
    for h,part in enumerate(['test','test_jpeg']):
        for t in [90,99]:
            base=dict(split=part,cutoff=t)
            items=[r for r in data if r['split']==part and float(r['confidence'])>=t/100]
            n=len(items);k=(n+9)//10
            g=np.array([r['stable']=='1' for r in items])
            x={m:np.array([float(r[m]) for r in items]) for m in METHODS}
            sel,order=choose(x,g,k)
            y=np.array([r['error']=='1' for r in items])
            seed=4012+t+10*h
            for sub,mask in [('all',np.ones(n,bool)),('stable',g)]:
                e=y[mask];s={m:v[mask] for m,v in x.items()}
                boot=rank_boot(s,e,seed+int(sub=='stable'))
                vals={}
                for m,a in s.items():
                    vals[m]=np.array([roc_auc_score(e,a),average_precision_score(e,a)])
                    perf.append(dict(**row(dict(**base,group=sub),m,vals[m],boot[m],['AUROC','AP']),n=len(e),errors=int(e.sum()),prevalence=e.mean()))
                for a,b in PAIRS:
                    diff=vals[a]-vals[b]
                    for j,column in enumerate(['AUROC','AP']):
                        lo,hi=interval((boot[a]-boot[b])[:,j])
                        paired.append(dict(**base,group=sub,metric=column,A=a,B=b,delta=diff[j],lo=lo,hi=hi))
            bt=review_boot(x,g,y,k,seed+8);vals={}
            flags={m:np.isin(np.arange(n),a) for m,a in sel.items()}
            for m,ix in sel.items():
                assert len(set(ix))==k
                a=flags[m];hits=int(y[ix].sum());st=int((g&y)[ix].sum())
                vals[m]=np.array([hits/y.sum(),st/(g&y).sum()])
                review.append(dict(**row(base,m,vals[m],bt[m],['recall','stable_recall']),budget=k,n=n,hits=hits,errors=int(y.sum()),
                    stable_slots=int(g[ix].sum()),stable_hits=st,stable_errors=int((g&y).sum()),precision=hits/k,
                    gained_vs_M1=int((a&~flags['M1']&y).sum()),lost_vs_M1=int((~a&flags['M1']&y).sum()),
                    stable_unique_vs_M1_and_Trust=int((a&~flags['M1']&~flags['Trust']&g&y).sum())))
            for a,b in PAIRS+[('M1+R-FG','Proportional'),('M1+R-FG','B')]:
                for j,column in enumerate(['recall','stable_recall']):
                    lo,hi=interval((bt[a]-bt[b])[:,j])
                    paired.append(dict(**base,group='global_budget',metric=column,A=a,B=b,delta=vals[a][j]-vals[b][j],lo=lo,hi=hi))
            for error in [0,1]:
                group=[r for r in items if r['stable']=='1' and int(r['error'])==error]
                for v in ['full','fg']:
                    gaps=np.array([float(r[v+'_gap']) for r in group])
                    support.append(dict(**base,error=error,view=v,n=len(group),positive=int((gaps>0).sum()),rate=(gaps>0).mean(),
                        median_R=np.median(gaps),mean_agreement=np.mean([float(r[v+'_agree']) for r in group]),
                        same_support_winner=sum(int(r['support_winner_same']) for r in group)))
            ranks={m:np.argsort(idx)+1 for m,idx in order.items()}
            for i,r in enumerate(items):
                flags_i={'review_'+m:int(flags[m][i]) for m in POL}
                decision.append(dict(**base,id=r['id'],error=int(y[i]),stable=int(g[i]),**flags_i))
                if g[i] and y[i]:
                    cases.append(dict(**base,id=r['id'],n=n,budget=k,**{'rank_'+m:int(a[i]) for m,a in ranks.items()},**flags_i))
            print(part,t,'hits / stable hits',[(r['method'],r['hits'],r['stable_hits']) for r in review[-9:]],flush=True)
    for filename,rows in [('ranking',perf),('review',review),('paired',paired),('stable_errors',cases),('support_summary',support),('decisions',decision)]:save(filename+'.csv',rows)
if __name__=='__main__':run()
