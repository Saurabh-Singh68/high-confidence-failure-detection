"""Oxford-IIIT Pet. Decode the two official archives without extracting file paths."""
import io,tarfile,urllib.request,hashlib,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parent
SIZE=96
W='squeezenet1_1-b8a52dc0.pth'
def download(name):
    p=R/name
    url=('https://download.pytorch.org/models/' if name==W else 'https://www.robots.ox.ac.uk/~vgg/data/pets/data/')+name
    if not p.exists():
        with urllib.request.urlopen(url,timeout=300) as res,p.with_suffix('.part').open('wb') as f:
            shutil.copyfileobj(res,f,1024*1024)
        p.with_suffix('.part').replace(p)
    return p

def prepare():
    import gzip
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(download('annotations.tar.gz').read_bytes()))) as tar:
        def labels(part):
            return {q[0]:int(q[1])-1 for q in (l.split() for l in tar.extractfile('annotations/'+part+'.txt').read().decode().splitlines())}
        train=labels('trainval');test=labels('test');names=list(train)+list(test)
        y=np.array(list(train.values())+list(test.values()))
        masks=[]
        for n in names:
            im=Image.open(io.BytesIO(tar.extractfile('annotations/trimaps/'+n+'.png').read()))
            tri=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.NEAREST))
            masks.append(tri!=2)  # retain subject and ambiguous border
        masks=np.stack(masks)
    lookup={k:i for i,k in enumerate(names)}
    x=np.zeros((len(names),SIZE,SIZE,3),dtype=np.uint8);found=set()
    archive=R/'pets.tgz' if (R/'pets.tgz').exists() else download('images.tar.gz')
    with tarfile.open(archive,'r|gz') as tar:
        for info in tar:
            key=Path(info.name).stem
            if info.isfile() and key in lookup and info.name.endswith('.jpg'):
                im=Image.open(io.BytesIO(tar.extractfile(info).read())).convert('RGB')
                x[lookup[key]]=np.asarray(im.resize((SIZE,SIZE),Image.Resampling.BILINEAR))
                found.add(key)
    assert len(found)==len(names)
    area=masks.mean((1,2)); valid=(area>.02)&(area<.98)
    orig=np.arange(len(names)); idx=orig[(orig<len(train))&valid]
    fit,rest=train_test_split(idx,train_size=.55,stratify=y[idx],random_state=717)
    det,val=train_test_split(rest,train_size=.7,stratify=y[rest],random_state=718)
    te=orig[(orig>=len(train))&valid]
    assert len(np.unique(np.r_[fit,det,val,te]))==valid.sum()
    np.savez(R/'pets.npz',images=x,mask=masks,y=y,names=names,fit=fit,det=det,val=val,test=te)
    print('valid split',*[len(a) for a in (fit,det,val,te)],'excluded',sum(~valid),flush=True)

class Fire(nn.Module):
    def __init__(self,d,s,e):
        super().__init__()
        self.squeeze=nn.Conv2d(d,s,1)
        self.expand1x1=nn.Conv2d(s,e,1)
        self.expand3x3=nn.Conv2d(s,e,3,padding=1)
    def forward(self,x):
        h=F.relu(self.squeeze(x))
        return torch.cat([F.relu(self.expand1x1(h)),F.relu(self.expand3x3(h))],1)

def encoder():
    path=download(W)
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='b8a52dc049b60e4b6ab68ad0df457362afab8b6304b2febdc1650a5dab4d7e7b'
    state=torch.load(path,map_location='cpu',weights_only=True)
    def pool():return nn.MaxPool2d(3,2,ceil_mode=True)
    model=nn.Sequential(nn.Conv2d(3,64,3,2),nn.ReLU(),pool(),Fire(64,16,64),Fire(128,16,64),pool(),
        Fire(128,32,128),Fire(256,32,128),pool(),Fire(256,48,192),Fire(384,48,192),Fire(384,64,256),Fire(512,64,256))
    model.load_state_dict({k[9:]:v for k,v in state.items() if k.startswith('features.')})
    return model.eval().to(memory_format=torch.channels_last)

@torch.no_grad()
def encode(net,x):
    a=((x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])).permute(0,3,1,2)
    return torch.cat([net(t).mean((2,3)) for t in a.split(128)])

if __name__=='__main__':
    torch.set_num_threads(5)
    prepare()
    with np.load(R/'pets.npz') as f: x=f['images']
    net=encoder()
    h=torch.cat([encode(net,torch.from_numpy(a).float()/255) for a in np.array_split(x,40)])
    np.save(R/'original.npy',h.numpy())
