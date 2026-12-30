"""Measure synchronized batch latency of the frozen inference path."""
from pathlib import Path
import sys,time,csv
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'phase6'))
import engine as e
from threadpoolctl import threadpool_limits

def main():
    e.verify()
    data=e.read(e.D/'external.npz')
    ox=e.read(e.F/'pets.npz')
    textures=e.texture(ox)
    masknet=e.masker()
    rows=[]
    for arch in 'AB':
        base=e.S if arch=='A' else e.D/'B'
        head=e.read(e.F/'head.npz' if arch=='A' else base/'head.npz')
        bank=e.read(e.P/'phase4/bank.npz' if arch=='A' else base/'support.npz')
        fitted=e.read(base/'frozen.npz')
        net=e.modelnet(arch)
        candidates=e.read(e.D/(arch+'_clean.npz'))['idx']
        for batch_size in [1,32]:
            for rep in range(6):
                ids=candidates[rep*batch_size:(rep+1)*batch_size]
                imgs=data['images'][ids]
                def clock():
                    if e.GPU=='cuda':e.torch.cuda.synchronize()
                    return time.perf_counter()
                if e.GPU=='cuda':e.torch.cuda.reset_peak_memory_stats()
                t0=clock();d=e.design(e.embed(net,imgs),head);t1=clock()
                mask=e.masks(masknet,imgs);t2=clock()
                d=e.features(net,head,bank,d,imgs,mask,textures,ids+100000,687);t3=clock()
                e.m.LINEAR=['B1','B4','F4'];_,scores=e.m.score(d,fitted);t4=clock()
                if rep:rows.append(dict(arch=arch,batch=batch_size,rep=rep,ms_original=(t1-t0)*1000,ms_mask=(t2-t1)*1000,ms_probes_and_support=(t3-t2)*1000,ms_all_readouts=(t4-t3)*1000,ms_total=(t4-t0)*1000,peak_allocated_MiB=e.torch.cuda.max_memory_allocated()/2**20 if e.GPU=='cuda' else 0))
    with (HERE/'cost.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    e.torch.set_num_threads(4)
    with threadpool_limits(limits=1):main()
