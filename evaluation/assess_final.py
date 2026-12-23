"""Evaluate only the five new adapters. Reuse audited untouched-policy results."""
from evaluate import *
import tempfile,hashlib,json,os,time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
root=Path('finalrun')
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
validation=range(390,395)
test=range(400,410)
lock=Lock()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read_result(dst,s,i):
    lines=(dst/'result').read_text().splitlines()
    v,=[l.split() for l in lines if l.startswith('VERIFIED ')]
    expected=(Path('fixed')/s/'lerobot').resolve()
    assert v[1]==s and int(v[2])==i and Path(v[3]).resolve()==expected,(v,s,i)
    r,=[l.split() for l in lines if l.startswith('OUTCOME ')]
    assert int(r[1])==i and r[2:4]==['0','0'] and r[5] in ['0','1']
    a=np.load(dst/'trace.npy')
    assert a.shape==(int(r[4]),12) and 0<len(a)<=500 and np.isfinite(a).all()
    return int(r[5])
def reference(mode,ids):
    return np.array([[read_result(Path('fixed/checked_evals')/str(mode)/f'{s}-{i}',s,i) for s in tasks] for i in ids])
def precheck():
    for mode,score in zip(range(0,5001,1000),[10,3,5,1,4,4]):
        assert reference(mode,validation).sum()==score
    assert reference(0,test).sum()==17
    assert sha(Path('checked_roll.py'))=='03b13ecb995052723da02d67b343e2136d2a43e9ebea1ad13c0f6ee016051608'
    print('Validated baseline and rollout script',flush=True)
def job(pair):
    s,i=pair
    dst=root/'eval'/str(mode)/f'{s}-{i}'
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists():
        assert (dst/'model.sha').read_text()==fingerprint
        return read_result(dst,s,i)
    env=dict(os.environ,D=str((Path('fixed')/s/'lerobot').resolve()),EXPECTED_TASK=s)
    assert Path(env['D']).parent.name==s
    for attempt in range(2):
        folder=Path(tempfile.mkdtemp(dir=root))
        with (folder/'result').open('w') as log:
            proc=subprocess.Popen(['py/bin/python','-u','checked_roll.py',str(i),'0','0',str(folder)],env=env,stdout=log,stderr=subprocess.STDOUT)
            start=time.monotonic()
            try:
                while proc.poll() is None:
                    if time.monotonic()-start>600:break
                    if (folder/'q.npz').exists():
                        with lock:answer(folder,lambda key,o:sample(weights,f,key,o))
                    else:time.sleep(.01)
            finally:
                if proc.poll() is None:proc.terminate();proc.wait()
        if proc.returncode==0:break
        print('Same-scene retry needed',s,i,folder,proc.returncode,flush=True)
    assert proc.returncode==0,folder
    y=read_result(folder,s,i)
    (folder/'model.sha').write_text(fingerprint)
    folder.rename(dst)
    print('OUTCOME',mode,s,i,y,flush=True)
    return y
def run(m,ids):
    global mode,weights,fingerprint
    mode=m
    path=root/f'{m}.msgpack'
    while not path.exists():
        if not Path('/proc/'+(root/'train.pid').read_text().strip()).exists() and not path.exists():
            raise RuntimeError('trainer stopped before checkpoint')
        time.sleep(10)
    fingerprint=sha(path)
    raw=serialization.msgpack_restore(path.read_bytes())
    assert jax.tree.structure(p.to_pure_dict())==jax.tree.structure(raw)
    p.replace_by_pure_dict(raw)
    weights=jax.tree.map(lambda x:x,p)
    assert all(np.array_equal(x,y) for x,y in zip(jax.tree.leaves(weights.to_pure_dict()),jax.tree.leaves(raw)))
    with ThreadPoolExecutor(6) as pool:
        scores=list(pool.map(job,[(s,i) for i in ids for s in tasks]))
    x=np.asarray(scores).reshape(-1,5)
    print('SCORE',mode,len(scores),x.sum(0),x.sum(),flush=True)
    return x

