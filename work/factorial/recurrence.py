"""Replay existing Oxford-IIIT Pet inputs, with no fitting or selection."""
from probes import *
from scipy.special import softmax
import gzip,csv,json
from scipy.stats import binomtest

torch.set_num_threads(4)
O=R.parents[1]/'outputs'/'pet_recurrence'
O.mkdir(exist_ok=True)
A=O/'Abyssinian_51'
A.mkdir(exist_ok=True)
def write(fn,rows):
    with (O/fn).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
with tarfile.open(fileobj=io.BytesIO(gzip.decompress((R/'annotations.tar.gz').read_bytes()))) as tar:
    def records(file):
        rows=[r.split() for r in tar.extractfile('annotations/'+file+'.txt').read().decode().splitlines() if r and r[0]!='#']
        return {r[0]:tuple(map(int,r[1:])) for r in rows}
    ann=records('test');master=records('list')
cls={v[0]-1:k.rsplit('_',1)[0] for k,v in ann.items()}
assert len(cls)==37 and all(master[k]==v and k.rsplit('_',1)[0]==cls[v[0]-1] for k,v in ann.items())
with np.load(R/'pets.npz') as d:
    x=d['images'];mask=d['mask'];fit=d['fit'];names=d['names']
textures=donors(x,mask,fit)
locations=[(i,y,k) for i in fit for y in (0,72) for k in (0,72) if not mask[i,y:y+24,k:k+24].any()]
assert len(locations)==len(textures)
h=np.load(R/'head.npz'); net=encoder()
def predict(b):
    emb=encode(net,b).numpy()
    return softmax(((emb-h['mean'])/h['scale'])@h['weight'].T+h['bias'],axis=1)
def preview(b,dest):
    Image.fromarray(b.mul(255).round().clamp(0,255).byte().numpy()).save(dest)
def params(k):
    if k=='reference':return 'JPEG quality 25 after resize to 96 x 96'
    if k=='mirror':return 'Horizontal reflection'
    if k=='background_only':return 'Nearest background fill, normalized Gaussian smoothing sigma 4 px in removed region'
    if k.startswith('control'):return 'Pixel RMS of pair'+k[-2:]+' matched by linear interpolation toward the farther RGB endpoint (black or white)'
    if k.startswith('pair'):return params('blur'+k[-2])+' then '+params('light'+k[-1])
    j=int(k[-1]); a=k[:-1];u=(j+1)/3
    if a=='blur':return f'Background Gaussian sigma {[1,2.5,5][j]} px, mask normalized'
    if a=='light':return f'RGB multiplier {[0.90,0.75,0.60][j]}'
    if a=='contrast':return f'Blend toward RGB 0.5 with weight {[0.15,0.30,0.45][j]}'
    if a=='saturation':return f'Blend toward grayscale (0.299 R + 0.587 G + 0.114 B) by 0.8 * {j+1}/3'
    if a in ['neutral','context']:return f'Background blend weight {j+1}/3 toward '+('RGB 0.5' if a=='neutral' else 'donor patch resized by bilinear interpolation')
    if a=='zoom_in':return 'Requested enlargement up to 0.20 * '+str(j+1)+'/3 capped at mask margin. Actual scale 1 for this photo'
    sign={'left_up':-1,'right_down':1,'zoom_out':0}[a]
    return f'Scale {1-.18*u:.2f}, normalized x and y translation {sign*.82*.18*u:.4f}, bilinear border padding'
out=[];counts=[];perprobe=[];ab=[];gallery=set();maxdelta=0;allrows=[]
for part in ['test','test_jpeg']:
    with np.load(R/(part+'.npz')) as f:d={k:f[k] for k in f.files}
    keys=list(d['keys'])
    chosen=[f'{a}{i}' for a in FAMILIES for i in range(3)]+[f'pair{i}{j}' for i in range(3) for j in range(3)]
    ix=[keys.index(key) for key in chosen]
    assert len(set(ix))==39
    p=softmax(d['original'].astype(float),1)
    v=softmax(d['logits'].astype(float),2)
    pred=p.argmax(1);conf=p.max(1);err=pred!=d['y']
    for name,y in zip(d['names'],d['y']):assert ann[name][0]==y+1
    flips=(v[:,ix].argmax(2)!=pred[:,None]).sum(1)
    same=flips==0;lowest=v[:,ix].max(2).min(1)
    fixed=v[:,ix][np.arange(len(v)),:,pred]
    assert np.array_equal(same,(np.argmax(d['logits'][:,ix],axis=2)==pred[:,None]).all(1))
    for cutoff in [.90,.99]:
        eligible=conf>=cutoff
        bad=eligible&err
        n=int(bad.sum()); b=int((bad&same).sum()); strict=int((bad&same&(lowest>=cutoff)).sum())
        def ci(a):
            lo,hi=binomtest(a,n).proportion_ci(method='wilson')
            return f'{lo:.6f} to {hi:.6f}'
        counts.append(dict(split=part,cutoff=cutoff,eligible=int(eligible.sum()),errors=n,no_flip_errors=b,no_flip_fraction=b/n,no_flip_wilson95=ci(b),strict_errors=strict,strict_fraction=strict/n,strict_wilson95=ci(strict)))
    for j in np.where(err)[0]:
        allrows.append(dict(split=part,image=d['names'][j],truth=cls[d['y'][j]],top1=cls[pred[j]],initial=conf[j],flips=flips[j],min_original_class_p=fixed[j].min(),all_90=int(same[j] and fixed[j].min()>=.90),all_99=int(same[j] and min(conf[j],fixed[j].min())>=.99)))
    sel=np.where(err&same)[0]; ids=d['ids'][sel]
    assert np.array_equal(names[ids],d['names'][sel])
    raw=x[ids] if part=='test' else np.stack([jpeg(a) for a in x[ids]])
    a=torch.tensor(raw).float()/255
    m=torch.tensor(mask[ids]).float()[...,None]
    ti=(ids*271+51)%len(textures)
    texture=F.interpolate(torch.tensor(textures[ti]).float().permute(0,3,1,2)/255,size=(96,96),mode='bilinear',align_corners=False).permute(0,2,3,1)
    batch={'reference':a,**dict(versions(a,m,texture))}
    assert list(batch)[1:]==keys
    delta=[]
    for key,batchx in batch.items():
        prob=p[sel] if key=='reference' else v[sel,keys.index(key)]
        rerun=predict(batchx)
        assert np.array_equal(rerun.argmax(1),prob.argmax(1))
        if key in chosen or key=='reference':
            assert np.array_equal(rerun.max(1)>=.9,prob.max(1)>=.9) and np.array_equal(rerun.max(1)>=.99,prob.max(1)>=.99)
        delta.append(abs(prob-rerun).max(1))
    delta=np.stack(delta).max(0)
    maxdelta=max(maxdelta,float(delta.max()))
    assert maxdelta<0.0001,maxdelta
    for pos,j in enumerate(sel):
        n=str(d['names'][j]);y=d['y'][j];q=v[j,ix];true=q[:,y];w=fixed[j];kk=w.argmin()
        gray=np.array([v[j,keys.index('neutral'+str(l)),y] for l in range(3)])
        record=dict(split=part,image=n,official_label=ann[n][0],truth=cls[y],prediction=cls[pred[j]],initial=conf[j],minimum=w.min(),minimum_probe=chosen[kk],median=np.median(w),probes_ge90=sum(w>=.9),probes_ge99=sum(w>=.99),true_reference=p[j,y],true_peak=true.max(),true_peak_probe=chosen[true.argmax()],true_gain_at_minimum=true[kk]-p[j,y],true_grey_mild=gray[0],true_grey_moderate=gray[1],true_grey_strong=gray[2],true_rises_each_gray_step=int((np.diff(np.r_[p[j,y],gray])>0).all()),unchanged_rms_below_1e_5=sum(d['rms'][j,ix]<1e-5),max_abs_replay_error=delta[pos])
        out.append(record)
        showcase=(w.min()>=.9 or n in ('Abyssinian_51','Siamese_37','Abyssinian_57','Siamese_240') or (part=='test_jpeg' and record['true_rises_each_gray_step']))
        if showcase:
            gallery.add(n)
            dest=O/(part+'_'+n)
            dest.mkdir(exist_ok=True)
        for key,batchx in batch.items():
            prob=p[j] if key=='reference' else v[j,keys.index(key)]
            role='reference' if key=='reference' else 'single' if key in chosen[:30] else 'joint' if key in chosen else 'auxiliary'
            meas=dict(split=part,image=n,probe=key,role=role,top1=cls[prob.argmax()],confidence=prob.max(),truth=cls[y],correct_p=prob[y],correct_rank=int((prob>prob[y]).sum()+1))
            if role!='auxiliary':
                perprobe.append(meas)
                if showcase:preview(batchx[pos],dest/(key+'.png'))
            if n=='Abyssinian_51' and part=='test_jpeg':
                preview(batchx[pos],A/(key+'.png'))
                ab.append(dict(**meas,parameters=params(key),rms_from_jpeg=float(rms(batchx[pos:pos+1]-a[pos:pos+1]).item()),**{'p_'+cls[i]:prob[i] for i in range(37)}))
        if n=='Abyssinian_51' and part=='test_jpeg':
            i,y0,x0=locations[ti[pos]]
            assert np.array_equal(textures[ti[pos]],x[i,y0:y0+24,x0:x0+24])
            np.savez_compressed(A/'inputs.npz',**{k:b[pos].numpy() for k,b in batch.items()},protected_mask=mask[ids[pos]],donor_rgb=texture[pos].numpy())
            (A/'donor.txt').write_text(f'Training image {names[i]} resized to 96 x 96. Patch top left (x,y) = ({x0},{y0}) with zero-based coordinates. Patch size 24 x 24. Texture index {ti[pos]}.')
    print(part,'stable wrong',len(sel),'max error',maxdelta,flush=True)
write('counts.csv',counts);write('no_flip_errors.csv',out);write('all_errors.csv',allrows);write('responses.csv',perprobe);write('Abyssinian_51/distributions.csv',ab)
assert len(ab)==51 and len(perprobe)==len(out)*40
print('Distinct',len(set(r['image'] for r in out)))
for part in ['test','test_jpeg']:
    t=[r for r in out if r['split']==part]
    print(part,'gray rise',sum(r['true_rises_each_gray_step'] for r in t),'gain at lowest',sum(r['true_gain_at_minimum']>0 for r in t))
with tarfile.open(R/'images.tar.gz','r|gz') as tar:
    for item in tar:
        if Path(item.name).stem in gallery and item.name.endswith('.jpg'):
            (O/Path(item.name).name).write_bytes(tar.extractfile(item).read())
assert all((O/(n+'.jpg')).is_file() for n in gallery)
print('done')
