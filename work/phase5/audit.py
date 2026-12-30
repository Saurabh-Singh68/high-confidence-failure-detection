from model import *
import math
from scipy.stats import mannwhitneyu
def run():
    ref=load('bank');a=load('frozen');v=load('allval');w=load('val');det=load('det')
    data=read('scores.csv')
    sets=[set(r['ids']) for r in [ref,v,det]]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i))
    assert set(w['ids'])<=sets[1]
    U=a['basis'];assert np.allclose(U.T@U,np.eye(128),atol=1e-10)
    centered=ref['x'].astype(float)-a['mean']
    assert (ref['z'].argmax(1)==ref['label']).all()
    assert np.allclose(centered@U,a['ref_res'])
    eig,V=np.linalg.eigh(centered.T@centered)
    assert np.allclose(V[:,:128]@V[:,:128].T,U@U.T,atol=1e-8)
    # Independent distances, with residuals projected back to 512-space.
    def distances(d):
        pred=d['z'].argmax(1);x=d['x'].astype(float)
        h=(x-a['mean'])@U@U.T;v=centered@U@U.T
        result=np.empty((len(pred),2))
        for j in range(37):
            rows=pred==j;cols=ref['label']==j
            if rows.any():
                for i,(b,c) in enumerate([(x,ref['x']),(h,v)]):
                    result[rows,i]=np.sort(np.linalg.norm(b[rows,None]-c[cols],axis=2),axis=1)[:,4]
        return result
    cal=distances(v);correct=v['label']==v['z'].argmax(1)
    assert np.allclose(cal[correct,1],a['B3_r'])
    analysis=[];peak=0
    for split in ['test','test_jpeg']:
        d=load(split);rows=[r for r in data if r['split']==split];m=d['z'].astype(float)
        assert not set(d['ids'])&set.union(*sets)
        assert list(d['names'])==[r['id'] for r in rows]
        diff=distances(d);pred=m.argmax(1)
        confidence=1/np.exp(m-m.max(1,keepdims=True)).sum(1)
        for i,r in enumerate(rows):
            assert int(r['error'])==int(pred[i]!=d['label'][i]) and int(r['stable'])==int(d['group'][i])
            assert abs(float(r['absolute'])-diff[i,0])<1e-8 and abs(float(r['residual'])-diff[i,1])<1e-8
            for method in ['B3','B3-HC']:
                sm=np.mean(a[method+'_m']<=confidence[i]);sr=np.mean(a[method+'_r']>diff[i,1])
                weight=float(a[method+'_w'])
                val=-weight*np.log(max(sm,1e-12))-(1-weight)*np.log(max(sr,1e-12))
                peak=max(peak,abs(val-float(r[method])))
            if split=='test' and r['id'] in ['Siamese_240','Siamese_228','Ragdoll_228']:
                dist=np.linalg.norm(a['raw']-d['raw'][i],axis=1)
                own=a['dense_class']==pred[i]
                alt=np.where(own,np.inf,dist).argmin()
                reference=correct&(v['label']==pred[i])
                analysis.append(dict(id=r['id'],raw_nearest_predicted=dist[own].min(),raw_nearest_alternative=dist[alt],raw_alternative_class=ref['classes'][a['dense_class'][alt]],
                    abs_distance=diff[i,0],res_distance=diff[i,1],absolute_percentile_pooled=np.mean(cal[correct,0]<=diff[i,0]),residual_percentile_pooled=np.mean(cal[correct,1]<=diff[i,1]),
                    birman_calibration_n=int(reference.sum()),absolute_percentile_birman=np.mean(cal[reference,0]<=diff[i,0]),residual_percentile_birman=np.mean(cal[reference,1]<=diff[i,1])))
    assert peak<1e-8,peak
    save('birman.csv',analysis)
    for r in read('ranking.csv'):
        arows=[z for z in data if z['split']==r['split'] and float(z['confidence'])>=int(r['band'])/100 and (r['group']=='all' or z['stable']=='1')]
        e=np.array([int(q['error']) for q in arows],bool);s=np.array([float(q[r['method']]) for q in arows])
        auc=mannwhitneyu(s[e],s[~e],method='asymptotic').statistic/(e.sum()*(~e).sum())
        ap=np.mean([e[s>=v].mean() for v in s[e]])
        assert abs(auc-float(r['AUROC']))<1e-10 and abs(ap-float(r['AP']))<1e-10
    recorded=read('decisions.csv')
    for r in read('review.csv'):
        items=sorted([z for z in data if z['split']==r['split'] and float(z['confidence'])>=int(r['band'])/100],key=lambda z:-float(z[r['method']]))
        k=math.ceil(len(items)*.1);st=[z for z in items if int(z['stable'])];fl=[z for z in items if not int(z['stable'])]
        q=math.floor(k*len(st)/len(items)+.5)
        group=items[:k] if r['policy']=='global' else st[:q]+fl[:k-q]
        keep={z['id'] for z in recorded if z['split']==r['split'] and z['band']==r['band'] and int(z[r['method']+'_'+r['policy']])}
        assert len(keep)==k and keep=={z['id'] for z in group}
        assert sum(int(z['error']) for z in group)==int(r['hits'])
        assert sum(int(z['error'])*int(z['stable']) for z in group)==int(r['stable_hits'])
    info=dict(passed=True,distance_pairs=len(data),max_canary_difference=peak,ranking_pairs=len(read('ranking.csv')),lists=len(read('review.csv')))
    (D/'audit.json').write_text(json.dumps(info,indent=2));print(info)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
