from stats import D,methods,views,load,process,roc_auc_score,average_precision_score,np,csv,json
from lock import verify,digest
from scipy.special import expit,softmax
from collections import Counter
import math
def check_bootstrap():
    rng=np.random.default_rng(7432)
    n=137;w=rng.multinomial(n,np.ones(n)/n,size=120);w[0,:]=1
    y=rng.random(n)<.4;g=rng.random(n)<.25;s=rng.integers(0,12,n)
    z,_=process(s,y,g,w)
    for j,k in enumerate(w):
        ids=np.repeat(np.arange(n),k)
        ranked=sorted(ids,key=lambda i:-s[i])
        st=[i for i in ranked if g[i]];un=[i for i in ranked if not g[i]]
        slots=math.ceil(.1*len(ids));q=math.floor(.5+slots*len(st)/len(ids))
        check=[]
        for a in [ranked,st]:
            check.extend([roc_auc_score(y[a],s[a]),average_precision_score(y[a],s[a])])
        for a in [ranked[:slots],st[:q]+un[:slots-q]]:
            check.extend([y[a].sum()/y[ids].sum(),(y[a]&g[a]).sum()/y[st].sum()])
        np.testing.assert_allclose(check,z[:,j],atol=1e-12)
def rows(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def run():
    check_bootstrap();verify()
    for k,v in json.loads((D/'trained.json').read_text()).items():assert digest(D/k)==v
    for p in [D.parent/'phase5',D/'B']:
        assert digest(p/'frozen.npz')==json.loads((p/'freeze.json').read_text())['sha256']
        sets=[set(np.load(p/(k+'.npz'))['ids']) for k in ['bank','det','allval']]
        assert len(set.union(*sets))==sum(map(len,sets))
        assert set(np.load(p/'val.npz')['ids'])<=sets[2]
    src=rows('sources');kept=[r for r in src if r['decision']=='keep']
    assert len(set(r['sha256'] for r in kept))==len(kept)
    assert all(int(r['distance'])>6 and int(r['index'])==i for i,r in enumerate(kept))
    table=rows('decisions');review=rows('review');ranking=rows('ranking')
    N=len(kept);maxdiff=0;lists=0;pairs=0
    for arch in 'AB':
        bank=np.load((D.parent/'phase5' if arch=='A' else D/'B')/'frozen.npz')
        for view in views:
            d=load(arch+'_'+view)
            assert len(d['logits'])==N
            p=softmax(d['logits'].astype(float),1);idx=d['idx']
            assert np.array_equal((d['f4'][:,0]>=.90),np.ones(len(idx),bool))
            for m in ['B1','B4','F4']:
                x=d['f4'][:,:46]
                if m=='F4':x=d['f4']
                if m=='B4':x=np.column_stack((x,d['B2']))
                out=expit((((x-bank[m+'_mean'])/bank[m+'_sd'])*bank[m+'_coef']).sum(1)+bank[m+'_bias'])
                maxdiff=max(maxdiff,np.max(np.abs(out-d[m])))
            assert np.allclose(d['Drop'],d['f4'][:,7:46:4].mean(1),atol=1e-10)
            assert np.allclose(1-p[idx].max(1),d['MSP'])
            for band in ['90','99']:
                def cond(r):return r['arch']==arch and r['view']==view and r['band']==band
                a=[r for r in table if cond(r)]
                for r in a:
                    i=int(r['idx'])
                    assert kept[i]['source']==r['source'] and kept[i]['label']==r['true']
                    assert int(r['pred'])==p[i].argmax() and int(r['error'])==int(r['true']!=r['pred'])
                for m in methods:
                    ordered=sorted(a,key=lambda row:-float(row[m]))
                    st=[r for r in ordered if int(r['stable'])];un=[r for r in ordered if not int(r['stable'])]
                    k=math.ceil(len(a)/10);q=math.floor(.5+k*len(st)/max(len(a),1))
                    for policy,sel in [('global',ordered[:k]),('proportional',st[:q]+un[:k-q])]:
                        t=next(r for r in review if cond(r) and r['method']==m and r['policy']==policy)
                        assert {r['source'] for r in sel}=={r['source'] for r in a if int(r[m+'_'+policy])}
                        assert sum(int(r['error']) for r in sel)==int(t['hits'])
                        assert sum(int(r['error'])*int(r['stable']) for r in sel)==int(t['stable_hits'])
                        lists+=1
                    for group,sub in [('all',ordered),('stable',st)]:
                        t=next(r for r in ranking if cond(r) and r['method']==m and r['group']==group)
                        y=np.array([int(r['error']) for r in sub]);s=np.array([float(r[m]) for r in sub])
                        if len(np.unique(y))==2:
                            assert abs(roc_auc_score(y,s)-float(t['AUROC']))<1e-10
                            assert abs(average_precision_score(y,s)-float(t['AP']))<1e-10
                            pairs+=1
    assert maxdiff<1e-10
    out=dict(passed=True,external_candidates=len(src),screening=dict(Counter(r['decision'] for r in src)),eligible_score_rows=len(table),review_lists=lists,metric_pairs=pairs,max_logistic_difference=float(maxdiff),expanded_synthetic_bootstraps_checked=120)
    print(out);(D/'audit.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
