from engine import *
# Validate the new execution environment on the old validation cohort only.
verify()
torch.set_num_threads(3)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.deterministic=True
with threadpool_limits(limits=1):
    ref=read(S/'val.npz');data=read(F/'pets.npz')
    net=modelnet('A');h=read(F/'head.npz')
    idx=ref['ids'];im=data['images'][idx]
    b=read(P/'phase4/bank.npz')
    z=features(net,h,b,design(embed(net,im),h),im,data['mask'][idx],texture(data),idx,687)
    cols=[0,1,2,3]+list(range(6,48))
    delta=np.abs(z['f4'][:,cols]-ref['f4'][:,cols])
    out=dict(n=len(idx),compared_columns=len(cols),excluded='Two random dropout columns use a different fixed seed',changed_class=int(np.sum(z['z'].argmax(1)!=ref['z'].argmax(1))),changed_stability=int(np.sum(z['group']!=ref['group'])),mean_abs=float(delta.mean()),max_abs=float(delta.max()),max_support_diff=float(delta[:,-2:].max()))
    print(out)
    (D/'parity.json').write_text(json.dumps(out,indent=2))
