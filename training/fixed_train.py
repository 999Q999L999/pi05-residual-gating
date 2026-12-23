from adapter import *
from flax import serialization
import time,sys
root=Path('fixed')
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
B=int(sys.argv[1])
acc=8//B
rng=np.random.default_rng(23)
g,p,f=build()
schedule=optax.warmup_cosine_decay_schedule(0.,5e-5,250,5000,5e-6)
tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,b2=.95,weight_decay=1e-10))
st=tx.init(p)
@jax.jit
def grad(p,f,o,a,key):
    def loss(q):
        return nnx.merge(g,q,f).compute_loss(key,o,a,train=True).mean()
    return jax.value_and_grad(loss)(p)
@jax.jit
def update(p,st,gr):
    gr=jax.tree.map(lambda v:v/acc,gr)
    u,st=tx.update(gr,st,p)
    return optax.apply_updates(p,u),st,optax.global_norm(gr)
@jax.jit
def add(x,y):return jax.tree.map(jnp.add,x,y)
data={}
pools=[]
for task in tasks:
    pool=[]
    for i in range(100):
        path=root/task/str(i)
        while not path.with_suffix('.npy').exists():time.sleep(3)
        with np.load(path.with_suffix('.npz')) as d:
            a=d['a']
            data[task,i]=(np.load(path.with_suffix('.npy'),mmap_mode='r'),d['s'],str(d['lang']),a)
            pool.extend((task,i,t) for t in range(len(a)))
    pools.append(pool)
    print(task,len(pool),flush=True)
def stream(pool):
    while True:
        for i in rng.permutation(len(pool)):yield pool[i]
streams=list(map(stream,pools))
start=time.time()
for step in range(1,5001):
    losses=[]
    for j in range(acc):
        rows=[]
        for k in range(B):
            task,i,t=next(streams[((step-1)*8+j*B+k)%5])
            im,s,lang,a=data[task,i]
            rows.append((im[t],s[t],lang,a[np.minimum(t+np.arange(50),len(a)-1)]))
        im,s,lang,a=zip(*rows)
        l,gr=grad(p,f,obs(np.stack(im),s,lang),norm(a,'actions'),jax.random.key(23+step*acc+j))
        total=gr if not j else add(total,gr)
        losses.append(l)
    p,st,gn=update(p,st,total)
    assert np.isfinite(float(gn))
    if step<=5 or step%25==0:print('step',step,round(time.time()-start,2),np.mean(losses),float(gn),flush=True)
    if step%1000==0:
        tmp=root/'save.tmp'
        tmp.write_bytes(serialization.to_bytes(p.to_pure_dict()))
        tmp.replace(root/f'{step}.msgpack')
