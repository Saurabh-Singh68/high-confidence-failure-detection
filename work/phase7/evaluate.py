from pathlib import Path
import sys,csv,json
import numpy as np
from scipy.special import softmax
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score,average_precision_score
HERE=Path(__file__).resolve().parent
P=HERE.parent/'phase6'
sys.path.insert(0,str(P))
import stats

def save(name, rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    sources=[r for r in csv.DictReader(open(P/'sources.csv')) if r['decision']=='keep']
    truth=np.array([int(r['label']) for r in sources]);N=len(truth)
    rng=np.random.default_rng(61337)
    weights=np.ones((2001,N),np.uint8)
    for i in range(2000):weights[i+1]=np.bincount(rng.integers(0,N,N),minlength=N)
    result=[];exclusions=[];groups=[];paired=[];macro=[]
    names=['F4','FALCON_fixed','FALCON_learned','DCF','ASRS']
    for arch in 'AB':
        condition={}
        for view in stats.views:
            d=stats.load(arch+'_'+view);extra=np.load(HERE/(arch+'_'+view+'.npz'))
            assert np.array_equal(extra['idx'],d['idx']) and np.array_equal(extra['F4'],d['F4'])
            p=softmax(d['logits'].astype(float),1);conf=p.max(1);err=p.argmax(1)!=truth
            area=stats.load(view+'_mask')['area'];ok=(area>.02)&(area<.98)
            for band in [90,99]:
                high=conf>=band/100;ex=high&~ok;inc=high&ok
                a=int(err[ex].sum());b=int(ex.sum()-a);c=int(err[inc].sum());f=int(inc.sum()-c)
                exclusions.append(dict(arch=arch,view=view,band=band,excluded=a+b,excluded_errors=a,excluded_rate=a/(a+b),included=c+f,included_errors=c,included_rate=c/(c+f),odds_ratio=fisher_exact([[a,b],[c,f]]).statistic))
                keep=high[d['idx']];ids=d['idx'][keep];y=err[ids];g=d['stable'][keep]
                for m in names:
                    s=extra[m][keep].astype(float);z,lists=stats.process(s,y,g,weights[:,ids])
                    condition[view,band,m]=z
                    result.append(dict(arch=arch,view=view,band=band,method=m,n=len(ids),errors=int(y.sum()),stable_errors=int((y&g).sum()),**stats.ci('AUROC',z[0]),**stats.ci('AP',z[1]),**stats.ci('stable_AUROC',z[2]),**stats.ci('stable_AP',z[3]),global_hits=int(y[lists[0]].sum()),proportional_hits=int(y[lists[1]].sum()),global_stable=int((y&g)[lists[0]].sum()),proportional_stable=int((y&g)[lists[1]].sum()),budget=len(lists[0])))
                for quartile in range(4):
                    select=extra['ASRS_group'][keep]==quartile
                    groups.append(dict(arch=arch,view=view,band=band,quartile=quartile+1,n=int(select.sum()),errors=int(y[select].sum()),stable_errors=int((y&g&select).sum())))
        means={m:np.mean([condition[v,90,m] for v in stats.views[1:]],axis=0) for m in names}
        for m,a in means.items():
            macro.append(dict(arch=arch,method=m,**stats.ci('AUROC',a[0]),**stats.ci('stable_AUROC',a[2]),**stats.ci('AP',a[1])))
            if m!='F4':
                delta=means['F4']-a
                paired.append(dict(arch=arch,comparison='F4-'+m,**stats.ci('AUROC',delta[0]),**stats.ci('stable_AUROC',delta[2])))
    for name,rows in [('scores.csv',result),('macro.csv',macro),('paired.csv',paired),('mask_exclusions.csv',exclusions),('asrs_groups.csv',groups)]:save(name,rows)
    print('Checked matched cohorts and sklearn metrics through Phase 6 stats.process')

if __name__=='__main__':main()
