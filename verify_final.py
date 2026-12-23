"""CPU check of the adapter, sampling order and available rollouts. No write access required."""
from pathlib import Path
from hashlib import sha256
from flax import serialization,traverse_util
import numpy as np
import json
root=Path('finalrun')
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
def snapshots():
    dig=sha256()
    rng=np.random.default_rng(23)
    pools=[]
    for task in tasks:
        pool=[]
        for i in range(100):
            a=np.load(Path('fixed')/task/f'{i}.npy',mmap_mode='r')
            pool.extend(f'{task} {i} {t}\n'.encode() for t in range(len(a)))
        pools.append([pool[n] for n in rng.permutation(len(pool))[:8000]])
    for i in range(8000):
        for pool in pools:dig.update(pool[i])
        if (i+1)%1600==0:yield (i+1)*5//8,dig.hexdigest()
log=(root/'train.log').read_text().splitlines()
for step,h in snapshots():
    if not any(s.startswith(f'SAVED {step} ') for s in log):continue
    assert f'SAVED {step} {h}' in log
    model=(root/f'{step}.msgpack').read_bytes()
    tree=traverse_util.flatten_dict(serialization.msgpack_restore(model))
    assert all(np.isfinite(x).all() for x in tree.values())
    b={'action':[],'vlm':[]}
    for key,x in tree.items():
        if key[-1].endswith('lora_b'):
            b['action' if any(k.endswith('_1') for k in key) else 'vlm'].append(bool(np.any(x)))
    assert b['action']==[True]*5 and b['vlm']==[False]*5,b
    print(step,sha256(model).hexdigest(),'order OK, adapter B nonzero',b)
for mode in range(0,5001,1000):
    parent=root/'eval'/str(mode) if mode else Path('fixed/checked_evals/0')
    fingerprint=sha256((root/f'{mode}.msgpack').read_bytes()).hexdigest() if mode and parent.exists() else None
    for ids in (range(390,395),range(400,410)):
        vals=[]
        for i in ids:
            for task in tasks:
                d=parent/f'{task}-{i}'
                if not d.exists():continue
                lines=(d/'result').read_text().splitlines()
                assert any(l.startswith(f'VERIFIED {task} {i} ') for l in lines)
                if mode:assert (d/'model.sha').read_text()==fingerprint
                vals.append(int(lines[-1].split()[-1]))
        if vals:print(mode,ids.start,'wins',sum(vals),'finished',len(vals),'planned',len(ids)*5)

