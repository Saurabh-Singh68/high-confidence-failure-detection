"""Post hoc sensitivity analysis. No changes to primary scores or selection."""
from analyze import *
def run():
    ref=reference()
    tr,v,t,j=[extract(s,ref) for s in ['det','val','test','test_jpeg']]
    def matrix(d,name):
        main,extra=name.split('+')
        diag=d['x']['M2_background'][:,-4:]
        return np.c_[d['x'][main],diag[:,1:] if extra=='BG' else diag[:,0]]
    scores={}; summary=[]; comparisons=[]
    for name in ['M2+BG','M2+FG','M1+BG','M1+FG']:
        opts=[]
        for c in [.01,.1,1.]:
            clf=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2500)).fit(matrix(tr,name),tr['e'])
            opts.append((auc(v['e'],clf.predict_proba(matrix(v,name))[:,1]),c,clf))
        _,c,clf=max(opts,key=lambda a:a[0])
        for part,d in [('test',t),('test_jpeg',j)]:
            score=clf.predict_proba(matrix(d,name))[:,1]
            scores[part,name]=score
            summary.append(dict(split=part,method=name,C=c,**stats(d['e'],score)))
    with (R/'predictions.csv').open() as f: data=list(csv.DictReader(f))
    output=[]
    for part,d in [('test',t),('test_jpeg',j)]:
        rows=[r for r in data if r['split']==part]
        assert [r['id'] for r in rows]==list(d['ids'])
        s={k:np.array([float(r[k]) for r in rows]) for k in ['M0','M1','M1_strength','M2','TTA_drop','MSP','M2_background']}
        s.update({k:a for (p,k),a in scores.items() if p==part})
        for ix,r in enumerate(rows):output.append(dict(split=part,id=r['id'],error=r['error'],**{k:a[ix] for k,a in s.items()}))
        for cutoff,pairs in [(0.9,[('M2+BG','M2'),('M2+FG','M2'),('M1+BG','M1'),('M1+FG','M1'),('M1','TTA_drop'),('M2+BG','M1+BG')]),
                             (.99,[('M2','M1_strength'),('M1','MSP'),('M1','M0')])]:
            keep=d['conf']>=cutoff
            for a,b in pairs:
                comparisons.append(dict(split=part,cutoff=cutoff,A=a,B=b,**delta(d['e'][keep],s[a][keep],s[b][keep])))
    csvout('posthoc_scores.csv',output);csvout('posthoc_metrics.csv',summary);csvout('posthoc_tests.csv',comparisons)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
