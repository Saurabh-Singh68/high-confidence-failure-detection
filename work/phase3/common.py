from pathlib import Path
import json,csv,math
import numpy as np
from scipy.special import expit,logit
R=Path(__file__).resolve().parent
def read(fn):
    with (R/fn).open(encoding='utf8') as f:return list(csv.DictReader(f))
def save(fn,rows):
    with (R/fn).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def quota(g,k,fraction):
    return max(k-int((~g).sum()),min(int(g.sum()),math.floor(k*fraction+.5)))
def pick(score,g,k,slots=None):
    order=np.argsort(-score,kind='stable')
    if slots is None:return order[:k]
    return np.r_[order[g[order]][:slots],order[~g[order]][:k-slots]]
def calibrated(s,g,coef):
    a,b,c=coef
    return expit(a+b*logit(np.clip(s,1e-12,1-1e-12))+c*g)
