"""Independent distance sorting, rank checks and outcome accounting."""
from scores import *
from scipy.spatial.distance import cdist
from scipy.stats import mannwhitneyu
def run():
    bank=load('bank'); rows=read('predictions.csv');ranks=read('ranking.csv');decisions=read('decisions.csv')
    assert len(bank['ids'])==len(set(bank['ids']))==2019
    tr=set(load('det')['names']);va=set(load('val')['names']);ref=set(bank['names'])
    assert not (tr&va or tr&ref or va&ref)
    seen=0;max_gap=0
    for part in ('test','test_jpeg'):
        d=load(part);a=[r for r in rows if r['split']==part]
        assert not (set(d['names'])&(tr|va|ref))
        assert list(d['names'])==[r['id'] for r in a]
        yhat=d['z'].argmax(1)
        assert all(r['label']==bank['classes'][v] for r,v in zip(a,d['y']))
        for view in ['full','fg']:
            assert np.max(np.abs(np.linalg.norm(bank[view],axis=1)-1))<1e-6
            dist=cdist(d[view],bank[view],metric='cosine')
            assert dist.min()>1e-8
            nearest=bank['y'][np.argsort(dist,axis=1)[:,:5]]
            agree=(nearest==yhat[:,None]).sum(1)/5
            sims=np.stack([1-np.sort(dist[:,bank['y']==i],axis=1)[:,:5].mean(1) for i in range(37)],1)
            for i,r in enumerate(a):
                top=np.argsort(-sims[i]);alt=next(k for k in top if k!=yhat[i])
                assert r[view+'_best']==bank['classes'][top[0]]
                assert r[view+'_alt']==bank['classes'][alt]
                assert float(r[view+'_agree'])==agree[i]
                diff=abs(sims[i,alt]-sims[i,yhat[i]]-float(r[view+'_gap']))
                max_gap=max(max_gap,diff);assert diff<1e-6
                seen+=1
    for r in ranks:
        a=[p for p in rows if p['split']==r['split'] and float(p['confidence'])>=int(r['cutoff'])/100 and (r['group']=='all' or int(p['stable']))]
        s=np.array([float(p[r['method']]) for p in a]);y=np.array([int(p['error']) for p in a],bool)
        value=mannwhitneyu(s[y],s[~y],method='asymptotic').statistic/(sum(y)*sum(~y))
        assert abs(value-float(r['AUROC']))<1e-10
        ap=np.mean([np.mean(y[s>=z]) for z in s[y]])
        assert abs(ap-float(r['AP']))<1e-10
    for r in read('review.csv'):
        a=[p for p in rows if p['split']==r['split'] and float(p['confidence'])>=int(r['cutoff'])/100]
        k=(len(a)+9)//10;m=r['method']
        if m in ('B','Proportional'):
            s=sorted([p for p in a if int(p['stable'])],key=lambda p:-float(p['M1']))
            f=sorted([p for p in a if not int(p['stable'])],key=lambda p:-float(p['M1']))
            n=int(k*(4/17 if m=='B' else len(s)/len(a))+.5)
            chosen=s[:n]+f[:k-n]
        else:chosen=sorted(a,key=lambda p:-float(p[m]))[:k]
        assert {z['id'] for z in chosen}=={z['id'] for z in decisions if z['split']==r['split'] and z['cutoff']==r['cutoff'] and int(z['review_'+m])}
        assert sum(int(z['error']) for z in chosen)==int(r['hits'])
        assert sum(int(z['error'])*int(z['stable']) for z in chosen)==int(r['stable_hits'])
    result=dict(checked_query_views=seen,max_abs_gap_difference=float(max_gap),checked_AUROC_AP_pairs=len(ranks),checked_lists=len(read('review.csv')),passed=True)
    (D/'audit.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run()
