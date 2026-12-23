from adapter import *
import time,sys,subprocess
from flax import serialization
def answer(folder,fn):
    q=folder/'q.npz'
    if not q.exists():return False
    with np.load(q) as d:
        o=obs(d['images'][None],d['s'][None],[str(d['lang'])])
        seed=int(d['seed'])
    q.unlink()
    a=np.asarray(fn(jax.random.key(seed),o))[0,:5,:12]
    a=a*(np.asarray(stats['actions']['std'][:12])+1e-6)+np.asarray(stats['actions']['mean'][:12])
    a[:,[6,11]]=np.where(a[:,[6,11]]<.5,-1.,1.)
    assert np.isfinite(a).all()
    np.save(folder/'a.tmp.npy',a)
    (folder/'a.tmp.npy').replace(folder/'a.npy')
    return True
def evaluate(mode):
    g,p,f=build()
    if mode!='base':
        p.replace_by_pure_dict(serialization.msgpack_restore(Path(f'runs/{mode}-1500.msgpack').read_bytes()))
    fn=nnx_utils.module_jit(nnx.merge(g,p,f).sample_actions)
    todo=[(i,0,0) for i in range(400,420)]
    todo+=[(i,1,s) for i in range(400,515) if Path(f'pairs/{i}.npz').exists() for s in (0,1)]
    for i,local,side in todo:
        folder=Path(f'runs/{mode}/{i}-{local}-{side}')
        folder.mkdir(exist_ok=True,parents=True)
        log=folder/'result'
        if log.exists() and 'OUTCOME' in log.read_text():continue
        for name in ('q.npz','a.npy'):(folder/name).unlink(missing_ok=True)
        with log.open('w') as file:
            proc=subprocess.Popen(['py/bin/python','-u','roll.py',str(i),str(local),str(side),str(folder)],stdout=file,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if not answer(folder,fn):time.sleep(.01)
        print(mode,i,local,side,proc.returncode,log.read_text().splitlines()[-1])
        if proc.returncode:raise RuntimeError(str(log))
if __name__=='__main__':evaluate(sys.argv[1])
