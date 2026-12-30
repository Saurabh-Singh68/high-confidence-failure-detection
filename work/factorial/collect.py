from probes import *
from threadpoolctl import threadpool_limits
import time
from sklearn.preprocessing import StandardScaler

def run():
    torch.manual_seed(861)
    with np.load(R/'pets.npz') as f: data={k:f[k] for k in f.files}
    fit=data['fit']; x=data['images']; y=data['y']; mask=data['mask']
    h=np.load(R/'original.npy')
    scale=StandardScaler().fit(h[fit])
    a=torch.tensor(scale.transform(h[fit]))
    head=nn.Sequential(nn.Dropout(.2),nn.Linear(a.shape[1],37))
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.01)
    labels=torch.from_numpy(y[fit]).long()
    for epoch in range(50):
        for ix in torch.randperm(len(fit)).split(128):
            opt.zero_grad()
            loss=F.cross_entropy(head(a[ix]),labels[ix])
            loss.backward();opt.step()
    head.eval()
    net=encoder()
    textures=donors(x,mask,fit)
    np.savez(R/'head.npz',mean=scale.mean_,scale=scale.scale_,weight=head[1].weight.detach().numpy(),bias=head[1].bias.detach().numpy())
    def predict(emb):return head(torch.tensor(scale.transform(emb))).detach()
    def collect(part,shift):
        ids=data[part]
        original=x[ids] if not shift else np.stack([jpeg(z) for z in x[ids]])
        if shift:
            emb=torch.cat([encode(net,torch.tensor(t).float()/255) for t in np.array_split(original,30)]).numpy()
        else: emb=h[ids]
        z=predict(emb); p=z.softmax(1); conf,pred=p.max(1)
        keep=(conf>=.90).numpy()
        print(part,shift,'total',len(ids),'high',sum(keep),'accuracy',np.mean(pred.numpy()==y[ids]),flush=True)
        emb=emb[keep];ids=ids[keep];original=original[keep]
        head.train()
        mc=torch.stack([predict(emb).softmax(1) for _ in range(10)]).numpy()
        head.eval()
        result={'ids':ids,'names':data['names'][ids],'y':y[ids],'original':z[keep].numpy(),
                'count':len(keep),'accuracy':np.mean(pred.numpy()==y[data[part]]),'mc':mc,
                'emb':emb,'small':original[:,::6,::6].mean(3)/255}
        scores={}; magnitude={}
        for start in range(0,len(ids),64):
            ix=ids[start:start+64]
            a=torch.tensor(original[start:start+64]).float()/255
            m=torch.tensor(mask[ix]).float()[...,None]
            texture=F.interpolate(torch.tensor(textures[(ix*271+51)%len(textures)]).float().permute(0,3,1,2)/255,
                size=(SIZE,SIZE),mode='bilinear',align_corners=False).permute(0,2,3,1)
            for key,im in versions(a,m,texture):
                scores.setdefault(key,[]).append(predict(encode(net,im).numpy()).numpy())
                magnitude.setdefault(key,[]).append(rms(im-a).flatten().numpy())
            if start%512==0: print(part,start,len(ids),flush=True)
        result['keys']=np.array(list(scores))
        result['logits']=np.stack([np.concatenate(v) for v in scores.values()],axis=1)
        result['rms']=np.stack([np.concatenate(v) for v in magnitude.values()],axis=1)
        np.savez_compressed(R/(part+('_jpeg' if shift else '')+'.npz'),**result)
    for s in ['det','val','test']:collect(s,False)
    collect('test',True)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        torch.set_num_threads(5)
        run()
