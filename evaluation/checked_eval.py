from evaluate import *
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
lock=Lock()
g,p,f=build()
import os,tempfile
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
models={}
base=jax.tree.map(lambda x:x,p)
@jax.jit
def sample(params,f,key,o):
    return nnx.merge(g,params,f).sample_actions(key,o)
def job(item):
    mode,i,s=item
    tag=f'{s}-{i}'
    dst=Path('fixed/checked_evals',mode,tag)
    dst.parent.mkdir(exist_ok=True,parents=True)
    if dst.exists():return int((dst/'result').read_text().split()[-1])
    folder=Path(tempfile.mkdtemp(dir='tmp'))
    with (folder/'result').open('w') as out:
        proc=subprocess.Popen(['py/bin/python','-u','checked_roll.py',str(i),'0','0',str(folder)],env=dict(os.environ,D=str(Path('fixed',s,'lerobot').resolve()),EXPECTED_TASK=s),stdout=out,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if (folder/'q.npz').exists():
                with lock:answer(folder,lambda key,o:sample(models[mode],f,key,o))
            else:time.sleep(.02)
    line=(folder/'result').read_text().splitlines()[-1]
    if proc.returncode or not line.startswith('OUTCOME'):raise RuntimeError((item,folder,line))
    if not dst.exists():folder.rename(dst)
    print(mode,s,line,flush=True)
    return int(line.split()[-1])

def run(mode,ids):
    if mode!='0':
        p.replace_by_pure_dict(serialization.msgpack_restore(Path(f'fixed/{mode}.msgpack').read_bytes()))
    models.clear()
    models[mode]=base if mode=='0' else jax.tree.map(lambda x:x,p)
    with ThreadPoolExecutor(6) as pool:
        scores=list(pool.map(job,[(mode,i,s) for i in ids for s in tasks]))
    print('SCORE',mode,len(scores),np.array(scores).reshape(-1,5).sum(0),sum(scores),flush=True)
    return sum(scores)
if sys.argv[1]=='check':
    run('0',range(390,395))
else:
    scores={m:run(str(m),range(390,395)) for m in range(0,5001,1000)}
    best=max(scores,key=scores.get)
    Path('fixed/checked_selection.txt').write_text(str((scores,best)))
    run(str(best),range(400,410))
    print('COMPLETE',best)
