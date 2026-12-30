from pathlib import Path
import csv,json,math,warnings
import numpy as np
from scipy.special import softmax,rel_entr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent
def read(f):
    with (D/f).open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def save(f,a):
    with (D/f).open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def load(part):
    with np.load(D/(part+'.npz')) as f:return {k:f[k] for k in f.files}
def evidence(query,refs,truths,pred):
    sim=query.astype(float)@refs.astype(float).T
    byclass=np.stack([np.partition(sim[:,truths==j],-5,axis=1)[:,-5:].mean(1) for j in range(37)],axis=1)
    idx=np.arange(len(pred));own=byclass[idx,pred].copy()
    high=byclass.argmax(1)
    other=byclass.copy();other[idx,pred]=-np.inf
    alt=other.argmax(1)
    nn=np.argsort(-sim,axis=1,kind='stable')[:,:5]
    agreement=(truths[nn]==pred[:,None]).mean(1)
    return dict(own=own,alt=alt,alt_sim=other[idx,alt],best=high,gap=other[idx,alt]-own,agree=agreement,nn=nn,byclass=byclass)
def compute(d,bank):
    assert not set(d['ids'])&set(bank['ids'])
    z=d['z'].astype(float);ix=np.arange(len(z));order=np.argsort(-z,axis=1);pred=order[:,0];rival=order[:,1]
    a,b=[evidence(d[k],bank[k],bank['y'],pred) for k in ['full','fg']]
    v=d['v'].astype(float);keys=list(d['keys'])
    pairs=[keys.index(f'pair{i}{j}') for i in range(3) for j in range(3)]
    assert keys[:30]==[f'{f}{j}' for f in 'blur light contrast saturation neutral context left_up right_down zoom_out zoom_in'.split() for j in range(3)]
    stable=(v[:,list(range(30))+pairs].argmax(2)==pred[:,None]).all(1)
    p=softmax(z,1);conf=p[ix,pred];m=z[ix,pred]-z[ix,rival];mc=d['mc'][:,ix,pred]
    base=np.c_[conf,conf-p[ix,rival],m,-(p*np.log(p+1e-50)).sum(1),mc.mean(0),mc.std(0)]
    z1=v[:,:30];pp=softmax(z1,2);mid=(pp+p[:,None])/2
    js=.5*(rel_entr(pp,mid)+rel_entr(p[:,None],mid)).sum(2)/np.log(2)
    drop=conf[:,None]-pp[ix,:,pred]
    single=np.stack([(z1.argmax(2)!=pred[:,None]).astype(float),drop,js,m[:,None]-(z1[ix,:,pred]-z1[ix,:,rival])],2)
    m1=np.c_[base,single.reshape(len(z),10,3,4).mean(2).reshape(len(z),-1)]
    return dict(x={'M1':m1,'M1+R':np.c_[m1,a['gap']],'M1+R-FG':np.c_[m1,a['gap'],b['gap']]},
                pred=pred,stable=stable,confidence=conf,full=a,fg=b,drop=drop.mean(1))
def main():
    bank=load('bank')
    labels=bank['classes']
    tr,va=load('det'),load('val')
    assert not set(tr['ids'])&set(va['ids'])
    train,val=compute(tr,bank),compute(va,bank)
    yt=train['pred']!=tr['y'];yv=val['pred']!=va['y']
    models={};grids=[]
    for name,x in train['x'].items():
        fits=[]
        for c in [.01,.1,1.]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2500)).fit(x,yt.astype(int))
            v=roc_auc_score(yv,model.predict_proba(val['x'][name])[:,1])
            fits.append((v,model,c))
            grids.append(dict(method=name,C=c,validation_auroc=v))
        au,model,c=max(fits,key=lambda item:item[0])
        models[name]=model
        print(name,c,au)
    save('validation_grid.csv',grids)
    output=[];neighbors=[];support=[]
    previous=read('prior.csv')
    for part in ['test','test_jpeg']:
        d=load(part)
        assert not set(d['ids'])&(set(tr['ids'])|set(va['ids']))
        obs=compute(d,bank);pred=obs['pred']
        old=[r for r in previous if r['split']==part]
        assert list(d['names'])==[r['id'] for r in old]
        scores={k:models[k].predict_proba(x)[:,1] for k,x in obs['x'].items()}
        for name,s in [('M1',scores['M1']),('TTA_drop',obs['drop'])]:
            delta=abs(np.array([float(r[name]) for r in old])-s).max()
            print(part,name,'max delta',delta);assert delta<1e-12
        for i,name in enumerate(d['names']):
            y=d['y'][i];e=int(pred[i]!=y)
            assert e==int(old[i]['error']) and int(obs['stable'][i])==int(old[i]['no_flip'])
            row=dict(split=part,id=name,label=labels[y],prediction=labels[pred[i]],confidence=obs['confidence'][i],stable=int(obs['stable'][i]),error=e,
                     M0=old[i]['M0'],M1=scores['M1'][i],Trust=old[i]['Trust'],TTA_drop=obs['drop'][i],R=obs['full']['gap'][i],**{k:scores[k][i] for k in ['M1+R','M1+R-FG']})
            row['support_winner_same']=int(obs['full']['best'][i]==obs['fg']['best'][i])
            for view in ['full','fg']:
                a=obs[view]
                for k in ['own','alt','alt_sim','best','gap','agree']:
                    row[view+'_'+k]=labels[a[k][i]] if k in ('best','alt') else a[k][i]
                row[view+'_true_similarity']=a['byclass'][i,y]
                row[view+'_true_rank']=int((a['byclass'][i]>a['byclass'][i,y]).sum()+1)
                if obs['stable'][i]:
                    neighbors.append(dict(split=part,id=name,view=view,**{f'neighbor_{j+1}':bank['names'][v] for j,v in enumerate(a['nn'][i])}))
                    support.append(dict(split=part,id=name,view=view,**{label:value for label,value in zip(labels,a['byclass'][i])}))
            output.append(row)
    save('predictions.csv',output);save('neighbors.csv',neighbors);save('class_support.csv',support)
if __name__=='__main__':
    warnings.simplefilter('ignore',FutureWarning)
    with threadpool_limits(limits=1):main()
