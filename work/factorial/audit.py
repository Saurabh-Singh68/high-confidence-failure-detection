"""Check the recorded labels, query grid, splits, confidence, AUROC and paired differences."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import mannwhitneyu
R=Path(__file__).resolve().parent

def read(name):
    with (R/name).open(encoding='utf-8') as f: return list(csv.DictReader(f))

def main():
    if (R/'pets.npz').exists():
        with np.load(R/'pets.npz') as f:
            rows=[dict(id=f['names'][i],split=s,label=f['y'][i]+1) for s in ['fit','det','val','test'] for i in f[s]]
        with (R/'splits.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    splits=read('splits.csv')
    assert len(set(r['id'] for r in splits))==len(splits)
    split_counts={p:sum(r['split']==p for r in splits) for p in ['fit','det','val','test']}
    predictions=read('predictions.csv')
    stats=read('metrics.csv')
    checked=0
    for part in ['det','val','test','test_jpeg']:
        allowed={r['id']:int(r['label']) for r in splits if r['split']==part.split('_')[0]}
        with np.load(R/(part+'.npz')) as f:
            names=f['names']; keys=list(f['keys']);z=f['original'];logits=f['logits']
            probs=softmax(z.astype(float),axis=1)
            pred=z.argmax(1);conf=probs.max(1)
            assert min(conf)>=.90-1e-6 and len(set(names))==len(names)
            assert all(allowed[n]==v+1 for n,v in zip(names,f['y']))
            assert len(allowed)==f['count'] and np.isfinite(logits).all()
            assert len(set(keys))==50
            pair=[keys.index(f'pair{i}{j}') for i in range(3) for j in range(3)]
            stable=(logits[:,list(range(30))+pair].argmax(2)==pred[:,None]).all(1)
            y=(pred!=f['y']).astype(int)
            if not part.startswith('test'):continue
            rows=[r for r in predictions if r['split']==part]
            assert list(names)==[r['id'] for r in rows]
            assert np.allclose(conf,[float(r['confidence']) for r in rows])
            assert np.array_equal(stable,[int(r['no_flip']) for r in rows])
            assert np.array_equal(y,[int(r['error']) for r in rows])
        aucs={}
        for r in stats:
            if r['split']!=part:continue
            m=r['method'];sub=r['subset']
            keep={'90':np.ones(len(y),bool),'99':conf>=.99,'stable':stable}[sub]
            a=y[keep];s=np.array([float(x[m]) for x in rows])[keep]
            n=len(a);k=int(np.ceil(n/10))
            assert n==int(r['n']) and a.sum()==int(r['errors'])
            assert a[np.argsort(-s,kind='stable')[:k]].sum()==int(r['hits'])
            if a.sum() in [0,n]:continue
            v=mannwhitneyu(s[a==1],s[a==0],method='asymptotic').statistic/(a.sum()*(n-a.sum()))
            assert abs(v-float(r['AUROC']))<1e-10
            if sub=='90':aucs[m]=v
            checked+=1
        for pair in read('comparisons.csv'):
            if pair['split']==part:
                assert abs(aucs[pair['A']]-aucs[pair['B']]-float(pair['delta']))<1e-10
    result=dict(passed=True,split_counts=split_counts,auc_checks=checked)
    print(result)
    (R/'audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
