from lock import D,digest,verify
import sys, json, csv, time
P=D.parent; F=P/'factorial'; S=P/'phase5'
sys.path[:0]=[str(D/'cuda'),str(F),str(P/'phase4'),str(S)]
import probes as pr, scores as old, model as m
import numpy as np, torch, torchvision as tv
from torch import nn
from torch.nn import functional as fn
from scipy.special import softmax
from scipy.ndimage import gaussian_filter, uniform_filter1d
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
GPU='cuda' if torch.cuda.is_available() else 'cpu'
methods=['MSP','Drop','B1','B2','B3','B4','F4']
views=['clean','blur','noise','motion']
def read(path):
    with np.load(path) as r:return {k:r[k] for k in r.files}
def save(name,rows):
    with (D/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def image_net(t):
    return ((t-t.new_tensor([.485,.456,.406]))/t.new_tensor([.229,.224,.225])).permute(0,3,1,2)
def modelnet(arch):
    if arch=='A':net=pr.encoder()
    else:
        net=tv.models.resnet18(weights=None)
        net.load_state_dict(torch.load(D/'raw/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'))
        net=nn.Sequential(*list(net.children())[:-2])
    return net.eval().requires_grad_(False).to(GPU,memory_format=torch.channels_last)
def masker():
    net=tv.models.segmentation.lraspp_mobilenet_v3_large(weights=None,weights_backbone=None,num_classes=21)
    net.load_state_dict(torch.load(D/'raw/lraspp_mobilenet_v3_large-d234d4ea.pth',weights_only=True,map_location='cpu'))
    cats=tv.models.segmentation.LRASPP_MobileNet_V3_Large_Weights.DEFAULT.meta['categories']
    assert cats[8]=='cat' and cats[12]=='dog'
    return net.eval().requires_grad_(False).to(GPU,memory_format=torch.channels_last)
def batches(n,b=96):
    for i in range(0,n,b):yield slice(i,min(i+b,n))
def rgb(x):return torch.as_tensor(x,device=GPU).float()/255
@torch.inference_mode()
def masks(net,images):
    out=[]
    for s in batches(len(images),32):
        z=fn.interpolate(image_net(rgb(images[s])),size=(256,256),mode='bilinear',align_corners=False)
        pred=net(z)['out'].argmax(1)
        out.append(fn.interpolate(((pred==8)|(pred==12)).float()[:,None],size=(96,96),mode='nearest')[:,0].bool().cpu().numpy())
    return np.concatenate(out)
def enc(net,x):return net(image_net(x)).mean((2,3))
@torch.inference_mode()
def embed(net,x,mask=None):
    out=[]
    for s in batches(len(x)):
        t=rgb(x[s])
        if mask is not None:t=torch.where(torch.as_tensor(mask[s],device=GPU)[...,None],t,.5)
        out.append(enc(net,t).cpu().numpy())
    return np.concatenate(out)
def fithead(a,y):
    torch.manual_seed(861);scale=StandardScaler().fit(a);t=torch.tensor(scale.transform(a));labels=torch.tensor(y).long()
    head=nn.Sequential(nn.Dropout(.2),nn.Linear(512,37))
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
    for epoch in range(50):
        for ix in torch.randperm(len(t)).split(128):
            opt.zero_grad();loss=fn.cross_entropy(head(t[ix]),labels[ix]);loss.backward();opt.step()
    return dict(mean=scale.mean_,scale=scale.scale_,weight=head[1].weight.detach().numpy(),bias=head[1].bias.detach().numpy())
def pen(raw,h):return ((raw-h['mean'])/h['scale']).astype('f')
def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
def design(raw,h):
    x=pen(raw,h);return dict(x=x,raw=raw,z=x@h['weight'].T+h['bias'])
def mc(x,h,seed):
    torch.manual_seed(seed)
    return torch.stack([fn.linear(fn.dropout(torch.from_numpy(x),.2),torch.from_numpy(h['weight']),torch.from_numpy(h['bias'])).softmax(1) for _ in range(10)]).numpy()
def sliced(d,k):return {n:v[k] for n,v in d.items()}
@torch.inference_mode()
def features(net,h,bank,d,im,mask,tex,idx,seed):
    keys=[];log=[];fg=[]
    for sl in batches(len(im),64):
        a=rgb(im[sl]);m0=torch.as_tensor(mask[sl],device=GPU).float()[...,None]
        texture=fn.interpolate(rgb(tex[(idx[sl]*271+51)%len(tex)]).permute(0,3,1,2),size=(96,96),mode='bilinear',align_corners=False).permute(0,2,3,1)
        ims=[];keys=[]
        with torch.device(GPU):
            for k,z in pr.versions(a,m0,texture):
                if not k.startswith('control'):keys.append(k);ims.append(z)
                if k=='pair22':break
        assert len(keys)==39
        full=torch.cat([enc(net,b) for b in torch.cat(ims).split(128)]).reshape(39,len(a),512).transpose(0,1).cpu().numpy()
        fg.append(unit(pen(full[:,keys.index('neutral2')],h)))
        log.append(design(full,h)['z'])
    inp=dict(z=d['z'],full=unit(d['x']),fg=np.concatenate(fg),ids=idx,keys=keys,mc=mc(d['x'],h,seed),v=np.concatenate(log))
    obs=old.compute(inp,bank)
    d.update(f4=obs['x']['M1+R-FG'],group=obs['stable'],drop=obs['drop'])
    return d
def texture(data):return pr.donors(data['images'],data['mask'],data['fit'])
def train():
    data=read(F/'pets.npz');ix=data['fit'];va=data['val'];net=modelnet('B')
    info=dict(python=sys.version,torch=torch.__version__,vision=tv.__version__,device=GPU,numpy=np.__version__)
    mask=masks(masker(),data['images'][va]);gt=data['mask'][va]
    info.update(oxford_validation_n=len(va),mean_IoU=float(np.mean((mask&gt).sum((1,2))/(mask|gt).sum((1,2)))),valid_masks=int(sum((mask.mean((1,2))>.02)&(mask.mean((1,2))<.98))))
    print(info,flush=True)
    (D/'runtime.json').write_text(json.dumps(info,indent=2))
    b=D/'B';b.mkdir(exist_ok=True)
    raw=embed(net,data['images'][ix]);h=fithead(raw,data['y'][ix]);np.savez(b/'head.npz',**h)
    fit=design(raw,h);np.savez(b/'bank.npz',**fit,label=data['y'][ix],ids=ix)
    bank=dict(ids=ix,full=unit(fit['x']),fg=unit(pen(embed(net,data['images'][ix],data['mask'][ix]),h)),y=data['y'][ix])
    np.savez(b/'support.npz',**bank)
    tex=texture(data)
    for i,key in enumerate(['det','val']):
        ids=data[key];im=data['images'][ids];v=design(embed(net,im),h)
        if key=='val':np.savez(b/'allval.npz',**v,label=data['y'][ids],ids=ids)
        keep=softmax(v['z'].astype(float),1).max(1)>=.90
        idx=ids[keep]
        d=features(net,h,bank,sliced(v,keep),im[keep],data['mask'][idx],tex,idx,680+i)
        np.savez(b/(key+'.npz'),**d,label=data['y'][idx],ids=idx)
        print(key,len(idx),flush=True)
    m.D=b;m.LINEAR=['B1','B4','F4']
    # Fit all three prespecified readouts. Ignore generic candidate selection in phase5.
    m.fit()
    record=json.loads((b/'freeze.json').read_text())
    record['candidate']='F4';record['choices'].pop('B3-HC',None)
    record['note']='Fixed a priori. Only C selected on Oxford validation. Unused Phase 5 calibration control excluded from testing.'
    (b/'freeze.json').write_text(json.dumps(record,indent=2))
    frozen=[b/k for k in ['head.npz','support.npz','freeze.json','frozen.npz','grid.csv']]+[D/'lock.json',D/'engine.py']
    (D/'trained.json').write_text(json.dumps({str(p.relative_to(D)):digest(p) for p in frozen},indent=2))
def corrupt(x,view):
    if view=='clean':return x
    a=np.empty_like(x)
    for i,v in enumerate(x):
        u=v.astype('f')/255
        if view=='noise':w=u+np.random.default_rng(6806+i).normal(0,.04,size=u.shape)
        elif view=='blur':w=gaussian_filter(u,1.2,axes=(0,1),mode='reflect',radius=4)
        elif view=='motion':w=uniform_filter1d(u,7,axis=1,mode='reflect')
        else:raise KeyError(view)
        a[i]=np.rint(w.clip(0,1)*255).astype('uint8')
    return a
def inference():
    for k,v in json.loads((D/'trained.json').read_text()).items():assert digest(D/k)==v
    test=read(D/'external.npz');original=test['images'];tex=texture(read(F/'pets.npz'))
    n=len(original);assert len(np.unique(test['names']))==n
    seg=masker();nets={arch:modelnet(arch) for arch in 'AB'}
    for j,view in enumerate(views):
        im=corrupt(original,view)
        assert im.shape==original.shape and im.dtype==np.uint8
        path=D/(view+'_mask.npz')
        if not path.exists():
            mask=masks(seg,im);area=mask.mean((1,2))
            rms=np.concatenate([np.mean(((im[s].astype('f')-original[s])/255)**2,axis=(1,2,3))**.5 for s in batches(n)])
            np.savez_compressed(path,mask=mask,area=area,rms=rms)
        ma=read(path);mask=ma['mask'];ok=(ma['area']>.02)&(ma['area']<.98)
        print(view,'masks',ok.sum(),'of',n,flush=True)
        for arch in 'AB':
            dest=D/(arch+'_'+view+'.npz')
            if dest.exists():continue
            base=S if arch=='A' else D/'B'
            bank=read(P/'phase4/bank.npz' if arch=='A' else base/'support.npz')
            h=read(F/'head.npz' if arch=='A' else base/'head.npz')
            frozen=read(base/'frozen.npz');net=nets[arch]
            whole=design(embed(net,im),h);z=whole['z']
            keep=ok&(softmax(z.astype(float),1).max(1)>=.9);ids=np.flatnonzero(keep)
            # External IDs are outside the Oxford index space.
            d=features(net,h,bank,sliced(whole,keep),im[keep],mask[keep],tex,ids+100000,687+j)
            m.LINEAR=['B1','B4','F4']
            _,scores=m.score(d,frozen)
            out={k:scores[k] for k in methods}
            assert all(np.isfinite(v).all() for v in out.values())
            np.savez_compressed(dest,idx=ids,logits=z,stable=d['group'],x=d['x'],raw=d['raw'],f4=d['f4'],**out)
            print(arch,view,len(ids),flush=True)
if __name__=='__main__':
    verify()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    with threadpool_limits(limits=1):
        if sys.argv[1]=='train':train()
        elif sys.argv[1]=='test':inference()
