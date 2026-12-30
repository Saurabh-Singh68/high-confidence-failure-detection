"""Read the original archive members without modification for visual review."""
from pathlib import Path
import csv,tarfile
D=Path(__file__).resolve().parent
folder=D/'photos';folder.mkdir(exist_ok=True)
targets=['Siamese_240','Siamese_228','Ragdoll_228']
ids=set(targets)
for r in csv.DictReader((D/'neighbors.csv').open()):
    if r['split']=='test' and r['id'] in targets:
        ids.update(r['neighbor_'+str(j)] for j in range(1,6))
with tarfile.open(D.parent/'factorial'/'images.tar.gz','r|gz') as tar:
    for t in tar:
        if t.isfile() and t.name.endswith('.jpg') and Path(t.name).stem in ids:
            (folder/Path(t.name).name).write_bytes(tar.extractfile(t).read())
assert all((folder/(n+'.jpg')).exists() for n in ids)
print(len(ids))
