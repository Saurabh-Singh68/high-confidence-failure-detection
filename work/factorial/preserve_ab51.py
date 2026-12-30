from probes import *
from scipy.special import softmax
import csv,gzip
torch.set_num_threads(3)
root=R.parents[1]/'outputs'/'abyssinian51'
out=root/'Abyssinian_51_case'
out.mkdir(exist_ok=True)
name='Abyssinian_51'
with tarfile.open(fileobj=io.BytesIO(gzip.decompress((R/'annotations.tar.gz').read_bytes()))) as tar:
    lines=[]
    for file in ['test.txt','list.txt']:
        raw=tar.extractfile('annotations/'+file).read().decode().splitlines()
        match=[s for s in raw if s.split()[:1]==[name]]
        print(file,match)
        assert len(match)==1 and match[0].split()[1:3]==['1','1']
        lines.extend([file,match[0]])
        if file=='list.txt':
            print(raw[:6])
            lines.extend(s for s in raw if s.startswith('#'))
    tri=tar.extractfile('annotations/trimaps/'+name+'.png').read()
    (out/'trimap.png').write_bytes(tri)
    (out/'label_records.txt').write_text('\n'.join(lines))
with tarfile.open(R/'images.tar.gz','r|gz') as tar:
    for item in tar:
        if item.name=='images/'+name+'.jpg':
            photo=tar.extractfile(item).read()
            break
assert photo==(root/'source.jpg').read_bytes()
(out/(name+'.jpg')).write_bytes(photo)
s=np.load(R/'test_jpeg.npz')
i=list(s['names']).index(name)
assert s['y'][i]==0
x=np.array(Image.open(io.BytesIO(photo)).convert('RGB').resize((96,96),Image.Resampling.BILINEAR))
assert np.array_equal(x,np.array(Image.open(root/'clean.png')))
q=jpeg(x)
assert np.array_equal(q,np.array(Image.open(root/'input.png')))
buf=io.BytesIO()
Image.fromarray(x).save(buf,format='JPEG',quality=25)
(out/'jpeg25.jpg').write_bytes(buf.getvalue())
mask=np.array(Image.open(io.BytesIO(tri)).resize((96,96),Image.Resampling.NEAREST))!=2
inp=torch.tensor(q[None]).float()/255
m=torch.tensor(mask[None]).float()[...,None]
tensors={'clean':torch.tensor(x[None]).float()/255,'jpeg25':inp}
for k,b in versions(inp,m,torch.zeros_like(inp)):
    if k.startswith('neutral'):
        assert torch.equal(b[0][mask],inp[0][mask])
        tensors[k]=b
        Image.fromarray((b[0].numpy()*255).round().astype(np.uint8)).save(out/(k+'.png'))
        if k=='neutral2':break
assert np.array_equal(np.asarray(Image.open(out/'neutral2.png')),np.asarray(Image.open(root/'neutral2.png')))
shutil.copyfile(root/'clean.png',out/'clean.png')
np.savez_compressed(out/'model_inputs.npz',**{k:b[0].numpy() for k,b in tensors.items()},protected_mask=mask)
for suffix in ['_probabilities.csv','.xlsx']:
    shutil.copyfile(root/(name+suffix),out/(name+suffix))
data={r['probe']:r for r in csv.DictReader(open(out/(name+'_probabilities.csv'),encoding='utf-8-sig'))}
classes={int(r['label'])-1:r['id'].rsplit('_',1)[0] for r in csv.DictReader(open(R/'splits.csv'))}
head=np.load(R/'head.npz')
net=encoder()
for k,b in tensors.items():
    emb=encode(net,b)[0].numpy()
    z=head['weight']@((emb-head['mean'])/head['scale'])+head['bias']
    p=softmax(z.astype(float))
    recorded=np.array([float(data[k]['p_'+classes[j]]) for j in range(37)])
    assert np.allclose(p,recorded,rtol=0,atol=1e-5)
    print(k,classes[p.argmax()],p[10],p[0],np.max(abs(p-recorded)))
print('Original',Image.open(out/(name+'.jpg')).size,hashlib.sha256(photo).hexdigest())
