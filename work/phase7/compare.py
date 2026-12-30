"""Supplementary fixed-model comparisons on Phase 6 cohorts."""
from pathlib import Path
import sys,time, io, json, csv
import numpy as np
from scipy.special import softmax
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from PIL import Image, ImageEnhance, ImageFilter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase6'))
import engine as e
import stats
from threadpoolctl import threadpool_limits

def falcon(x, bank, head):
    """Multiclass feature-space adaptation of Eqs. 7–22."""
    ref=bank['x'].astype(float)
    labels=bank['label']
    mu=ref.mean(0)
    var=ref.var(0)+1e-8
    q50,q95=np.quantile(((ref-mu)**2/var).mean(1),[.5,.95])
    p=softmax(x@head['weight'].T+head['bias'],axis=1)
    pred=p.argmax(1)
    conf=p.max(1)
    nn=np.argsort(cdist(x,ref),axis=1,kind='stable')[:,:10]
    supp=1-np.clip((((x-mu)**2/var).mean(1)-q50)/(q95-q50),0,1)
    vote=np.stack([(labels[nn]==k).mean(1) for k in range(37)],1)
    agree=vote.max(1)
    refpred=bank['z'].argmax(1)
    agrpred=(refpred[nn]==pred[:,None]).mean(1)
    mixes=np.concatenate([(1-lam)*x[:,None,:]+lam*ref[nn] for lam in [.1,.2,.3]],axis=1)
    probs=softmax(mixes@head['weight'].T+head['bias'],axis=2)
    own=probs[np.arange(len(x))[:,None],np.arange(probs.shape[1])[None,:],pred[:,None]]
    drift=np.abs(own-conf[:,None])
    lc=(probs.argmax(2)==pred[:,None]).mean(1)
    odds=np.log(np.clip(own,1e-12,1-1e-12)/np.clip(1-own,1e-12,1))
    margin=conf-np.sort(p,axis=1)[:,-2]
    ent=-(p*np.log(p+1e-50)).sum(1)
    features=np.column_stack([conf,margin,ent,supp,agree,agrpred,drift.mean(1),drift.max(1),lc,odds.var(1)])
    return features,1.3*conf+drift.mean(1)+.8*drift.max(1)+(1-lc)+.8*(1-supp)+.7*(1-agree)

def visual(net,head,images,raw,z,seed):
    """DCF six mild operators, plus ASRS four rotations with same encoder."""
    base=softmax(z.astype(float),1)
    conf=base.max(1);pred=base.argmax(1)
    out=[]
    rng=np.random.default_rng(seed)
    for angle in [-30,-15,15,30]:
        transformed=np.stack([np.asarray(Image.fromarray(a).rotate(angle,resample=Image.Resampling.BILINEAR,fillcolor=(128,128,128))) for a in images])
        out.append(np.linalg.norm(e.embed(net,transformed)-raw,axis=1))
    asrs=np.sum(out,0)
    ls=[];cd=[]
    for op in ['rot','light','noise','contrast','blur','jpeg']:
        if op=='noise':
            transformed=np.rint(np.clip(images.astype(float)/255+rng.normal(0,.01,images.shape),0,1)*255).astype('uint8')
        else:
            arr=[]
            for a in images:
                im=Image.fromarray(a)
                if op=='rot': im=im.rotate(2,resample=Image.Resampling.NEAREST,fillcolor=(0,0,0))
                elif op=='light': im=ImageEnhance.Brightness(im).enhance(1.1)
                elif op=='contrast': im=ImageEnhance.Contrast(im).enhance(1.1)
                elif op=='blur':
                    from scipy.ndimage import gaussian_filter
                    im=Image.fromarray(np.rint(gaussian_filter(np.asarray(im,dtype=float),.5,axes=(0,1),radius=1,mode='reflect')).astype('uint8'))
                else:
                    b=io.BytesIO();im.save(b,format='JPEG',quality=75);im=Image.open(b).convert('RGB')
                arr.append(np.asarray(im))
            transformed=np.stack(arr)
        q=softmax(e.design(e.embed(net,transformed),head)['z'].astype(float),1)
        ls.append(q.argmax(1)==pred)
        cd.append(np.abs(q.max(1)-conf))
    return asrs, .5*(1-np.mean(ls,0))+.5*np.mean(cd,0)

def main():
    e.verify()
    data=e.read(HERE.parent/'phase6'/'external.npz')
    ox=e.read(e.F/'pets.npz')
    for arch in 'AB':
        folder=e.S if arch=='A' else e.D/'B'
        bank=e.read(folder/'bank.npz')
        head=e.read(e.F/'head.npz' if arch=='A' else folder/'head.npz')
        train=e.read(folder/'det.npz');val=e.read(folder/'val.npz')
        tr,_=falcon(train['x'],bank,head);va,_=falcon(val['x'],bank,head)
        yt=train['z'].argmax(1)!=train['label'];yv=val['z'].argmax(1)!=val['label']
        scale=StandardScaler().fit(tr)
        choices=[]
        for c in [.01,.1,1]:
            clf=LogisticRegression(C=c,max_iter=2500).fit(scale.transform(tr),yt,sample_weight=1+yt.astype(float))
            choices.append((roc_auc_score(yv,clf.predict_proba(scale.transform(va))[:,1]),-c,clf))
        auc,negc,clf=max(choices,key=lambda k:k[:2])
        np.savez(HERE/(arch+'_fit.npz'),mean=scale.mean_,scale=scale.scale_,coef=clf.coef_,bias=clf.intercept_,C=-negc,validation_auc=auc)
        net=e.modelnet(arch)
        valimg=ox['images'][val['ids']]
        valasrs,_=visual(net,head,valimg,val['raw'],val['z'],700)
        quartiles=np.quantile(valasrs,[.25,.5,.75])
        print(arch,'fit',auc,-negc,quartiles,flush=True)
        for j,view in enumerate(e.views):
            d=e.read(e.D/(arch+'_'+view+'.npz'))
            x=d['x']; ids=d['idx']
            images=e.corrupt(data['images'],view)[ids]
            t=time.perf_counter()
            features,fixed=falcon(x,bank,head)
            learned=clf.predict_proba(scale.transform(features))[:,1]
            asrs,dcf=visual(net,head,images,d['raw'],d['logits'][ids],701+j)
            np.savez_compressed(HERE/(arch+'_'+view+'.npz'),idx=ids,FALCON_fixed=fixed,FALCON_learned=learned,DCF=dcf,ASRS=asrs,ASRS_group=np.searchsorted(quartiles,asrs,side='left'),F4=d['F4'])
            print(arch,view,len(ids),round(time.perf_counter()-t,2),flush=True)

if __name__=='__main__':
    e.torch.set_num_threads(4)
    e.torch.backends.cudnn.allow_tf32=False
    e.torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(limits=1):main()
