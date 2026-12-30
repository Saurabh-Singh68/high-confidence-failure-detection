"""Align exploratory DCF operators to the published Table 2 settings."""
from compare import *
if __name__=='__main__':
    e.torch.set_num_threads(4)
    with threadpool_limits(limits=1):
        data=e.read(e.D/'external.npz')
        for arch in 'AB':
            folder=e.S if arch=='A' else e.D/'B'
            head=e.read(e.F/'head.npz' if arch=='A' else folder/'head.npz')
            net=e.modelnet(arch)
            for j,view in enumerate(e.views):
                p=HERE/(arch+'_'+view+'.npz')
                d=e.read(e.D/(arch+'_'+view+'.npz'));saved=e.read(p)
                a,b=visual(net,head,e.corrupt(data['images'],view)[d['idx']],d['raw'],d['logits'][d['idx']],701+j)
                saved['DCF']=b
                np.savez_compressed(p,**saved)
                print(arch,view,flush=True)
