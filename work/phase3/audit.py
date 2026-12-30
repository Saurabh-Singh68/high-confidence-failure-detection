"""Reconstruct every list by sorting records independently. Check against Phase 2."""
from common import *
from collections import Counter
import itertools
rules=json.loads((R/'locked.json').read_text())
test=read('test_scores.csv');v=read('validation.csv');metrics=read('policies.csv');picks=read('image_decisions.csv')
def rank(rows,key='M1'):return sorted(rows,key=lambda r: -float(r[key]))
def stable(r):return int(r['no_flip'])==1
def hits(rows):return sum(int(r['error']) for r in rows)
def quota_fit(rows):
    k=(len(rows)+9)//10
    a=rank(rows);sg=[r for r in a if stable(r)];fg=[r for r in a if not stable(r)]
    options=[]
    for j in range(k+1):
        trial=sg[:j]+fg[:k-j]
        if len(trial)==k and hits(trial)>=hits(a[:k]):
            options.append((hits(sg[:j]),hits(trial),-j))
    return -max(options)[2]
assert quota_fit(v)==4
loo=Counter(quota_fit(v[:j]+v[j+1:]) for j in range(len(v)))
print('leave-one-out stable slots',loo)
output=[]
for (part,threshold),it in itertools.groupby(picks,lambda r:(r['split'],r['cutoff'])):
    rows=list(it)
    expected=[r for r in test if r['split']==part and float(r['confidence'])>=float(threshold)/100]
    assert [r['id'] for r in rows]==[r['id'] for r in expected]
    k=(len(rows)+9)//10
    for r,o in zip(rows,expected):
        assert r['no_flip']==o['no_flip'] and r['error']==o['error'] and r['M1']==o['M1']
        a,b,c=rules['C'];s=float(r['M1'])
        r['check']=a+b*math.log(s/(1-s))+c*int(r['no_flip'])
        assert abs(1/(1+math.exp(-r['check']))-float(r['calibrated']))<1e-12
    sg=rank([r for r in rows if stable(r)]);fg=rank([r for r in rows if not stable(r)])
    for m in metrics:
        if (m['split'],m['cutoff'])!=(part,threshold):continue
        policy=m['policy']
        if policy in ['A','global_cal']:listed=rank(rows)[:k]
        elif policy=='C':listed=rank(rows,'check')[:k]
        elif policy in ['B','B_balanced','proportional']:
            frac=len(sg)/len(rows) if policy=='proportional' else rules[policy]
            j=min(len(sg),max(k-len(fg),int(.5+k*frac)))
            listed=sg[:j]+fg[:k-j]
        else:listed=rank(expected,policy)[:k]
        flagged=[r for r in rows if int(r['review_'+policy])]
        assert {r['id'] for r in flagged}=={r['id'] for r in listed}
        assert len(listed)==len(flagged)==int(m['budget'])==k
        assert hits(listed)==int(m['hits']) and hits([r for r in listed if stable(r)])==int(m['stable_hits'])
        if policy=='A':
            assert hits(listed)=={('test','90'):80,('test_jpeg','90'):64,('test','99'):21,('test_jpeg','99'):11}[part,threshold]
    output.append(dict(split=part,cutoff=threshold,selected=k,checked_policies=len([m for m in metrics if (m['split'],m['cutoff'])==(part,threshold)])))
assert len(output)==4
(R/'audit.json').write_text(json.dumps(dict(verified=output,leave_one_out_B_slots=dict(sorted(loo.items()))),indent=2))
print('44 lists match, including case IDs')
