"""Controlled transformations. Inputs are batches of RGB photos in [0,1]."""
from prepare import *
import math

FAMILIES=['blur','light','contrast','saturation','neutral','context','left_up','right_down','zoom_out','zoom_in']
def rms(x): return x.square().mean((1,2,3),keepdim=True).sqrt()

def smooth(x,sigma):
    k=math.ceil(3*sigma)
    row=torch.arange(-k,k+1).float()
    weights=torch.softmax(-.5*(row/sigma)**2,0)
    z=x.permute(0,3,1,2)
    for a,b in [(1,-1),(-1,1)]:
        w=weights.view(1,1,a,b).repeat(z.size(1),1,1,1)
        z=F.conv2d(z,w,padding='same',groups=z.size(1))
    return z.permute(0,2,3,1)

def safe_pose(x,mask,fraction,sign):
    # Zoom out creates space for translation. Zoom in uses only empty margins.
    n,h,w,_=x.shape
    xy=torch.linspace(-1+1/h,1-1/h,h)
    yy,xx=torch.meshgrid(xy,xy,indexing='ij')
    grid=torch.stack([xx,yy],-1)[None]
    if sign==2:
        extent=(grid.abs().amax(-1)*mask[...,0]).flatten(1).amax(1)
        lim=(1/(extent+1/h).clamp_min(.1)-1).clamp_min(0)
        scale=1+torch.minimum(lim,torch.tensor(.20))*fraction
        grid=grid/scale[:,None,None,None]
    else:
        pad=.18*fraction
        grid=((grid-sign*pad*.82)/(1-pad)).expand(n,-1,-1,-1)
    return F.grid_sample(x.permute(0,3,1,2),grid,align_corners=False,padding_mode='border').permute(0,2,3,1)

def versions(x,mask,texture):
    bg=1-mask
    blurs=[]; lights=[.90,.75,.60]
    for s in [1.,2.5,5.]:
        # Normalized convolution avoids spreading foreground into the background.
        z=smooth(torch.cat([x*bg,bg],-1),s)
        blur=mask*x+bg*z[...,:3]/z[...,3:].clamp_min(1e-7)
        assert ((blur-x)*mask).abs().max()<1e-6
        blurs.append(blur)
    neutral=x*mask+.5*bg
    replacement=x*mask+texture*bg
    assert ((replacement-x)*mask).abs().max()==0
    gray=(x*torch.tensor([.299,.587,.114])).sum(-1,keepdim=True)
    for k in FAMILIES:
        for j,u in enumerate([1/3,2/3,1.]):
            if k=='blur': v=blurs[j]
            elif k=='light': v=x*lights[j]
            elif k=='contrast': v=x*(1-.45*u)+.5*.45*u
            elif k=='saturation': v=x*(1-.8*u)+gray*.8*u
            elif k=='neutral': v=torch.lerp(x,neutral,u)
            elif k=='context': v=torch.lerp(x,replacement,u)
            else: v=safe_pose(x,mask,u,{'left_up':-1,'right_down':1,'zoom_out':0,'zoom_in':2}[k])
            yield k+str(j),v
    for j,b in enumerate(blurs):
        for i,l in enumerate(lights):
            joint=b*l
            yield f'pair{j}{i}',joint
            # Use the longer ray towards white/black, matching the RMS exactly.
            target=(rms(1-x)>rms(x)).float()
            alpha=rms(joint-x)/rms(target-x).clamp_min(1e-6)
            yield f'control{j}{i}',torch.lerp(x,target,alpha.clamp(max=1))
    # Fill the object region from the nearest annotated background and smooth it.
    from scipy.ndimage import distance_transform_edt
    fill=[]
    for im,m in zip(x,mask):
        iy,ix=distance_transform_edt(m[...,0].numpy(),return_distances=False,return_indices=True)
        fill.append(im[iy,ix])
    z=smooth(torch.stack(fill),4.)
    yield 'background_only',x*bg+mask*z/smooth(torch.ones_like(mask),4.)
    yield 'mirror',x.flip(2)

def donors(x,mask,fit):
    # Only use background patches from classifier fitting photos, never labels.
    patches=[]
    for idx in fit:
        for y in [0,72]:
            for k in [0,72]:
                if not mask[idx,y:y+24,k:k+24].any():
                    patches.append(x[idx,y:y+24,k:k+24])
    return np.stack(patches)

def jpeg(x):
    buf=io.BytesIO()
    Image.fromarray(x).save(buf,format='JPEG',quality=25)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))
