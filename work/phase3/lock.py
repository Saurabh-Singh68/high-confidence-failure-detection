"""Only clean validation records are read here."""
from common import *
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from fractions import Fraction
import hashlib
v=read('validation.csv')
g=np.array([bool(int(r['no_flip'])) for r in v]);s=np.array([float(r['M1']) for r in v]);y=np.array([int(r['error']) for r in v])
k=math.ceil(len(y)*.1);base=pick(s,g,k)
assert len(y)==168 and y.sum()==43 and (y*g).sum()==3
rows=[]
for z in range(max(k-sum(~g),0),min(k,sum(g))+1):
    t=pick(s,g,k,z)
    h=int(y[t].sum());st=int((y*g)[t].sum())
    rows.append(dict(stable_slots=z,flip_slots=k-z,total_hits=h,stable_hits=st,flip_hits=h-st,balanced_recall=.5*(st/(g*y).sum()+(h-st)/(~g*y).sum())))
b=max([r for r in rows if r['total_hits']>=y[base].sum()],key=lambda r:(r['stable_hits'],r['total_hits'],-r['stable_slots']))
bal=max(rows,key=lambda r:(r['balanced_recall'],r['total_hits'],-r['stable_slots']))
save('validation_allocations.csv',rows)
def fit(group):
    X=np.c_[np.ones(len(s)),logit(np.clip(s,1e-12,1-1e-12)),g if group else np.zeros(len(s))]
    def fun(w):
        z=X@w;d=np.array([0,w[1]-1,w[2]])
        return np.logaddexp(0,(1-2*y)*z).sum()+d@d/2, X.T@(expit(z)-y)+d
    r=minimize(fun,np.array([0.,1.,0.]),jac=True,bounds=[(None,None),(1e-6,None),(None,None)],method='L-BFGS-B',options={'ftol':1e-14,'gtol':1e-9})
    assert r.success
    return r.x.tolist()
rules=dict(validation_n=len(y),budget=k,base_hits=int(y[base].sum()),base_stable_slots=int(g[base].sum()),B=b['stable_slots']/k,B_balanced=bal['stable_slots']/k,C=fit(True),global_cal=fit(False),validation_sha256=hashlib.sha256((R/'validation.csv').read_bytes()).hexdigest())
scores={'A':s,'C':calibrated(s,g,rules['C']),'global_cal':calibrated(s,g,rules['global_cal'])}
rules['validation_cutoffs']={name:float(np.sort(score[y==1])[::-1][math.ceil(.95*y.sum())-1]) for name,score in scores.items()}
(R/'locked.json').write_text(json.dumps(rules,indent=2))
print(rules);print(b,bal)
