from repeat_velocity import *
import time,hashlib
root=Path('fixed')
dest=Path('finalrun')
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
B,acc=2,4
rng=np.random.default_rng(23)
assert not list(dest.glob('*.msgpack'))
tests()
g,all_p,f=build()
teacher,language=all_p.split(nnx_utils.PathRegex('.*_1/.*'),...)
assert len(jax.tree.leaves(teacher))==10 and len(jax.tree.leaves(language))==10
p=jax.tree.map(lambda x:x,teacher)
print('trainable',sum(v.size for v in jax.tree.leaves(p)))
schedule=optax.warmup_cosine_decay_schedule(0.,5e-5,250,5000,5e-6)
tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(schedule,b2=.95,weight_decay=1e-10))
st=tx.init(p)
@jax.jit
def grad(p,teacher,language,f,o,a,key,valid):
    m=nnx.merge(g,teacher,language,f)
    o,ctx,x,t,target,means=supervised_target(m,o,a,key,valid)
    def loss(q):
        v=velocity(nnx.merge(g,q,language,f),o,ctx,x,t)
        e=(v-target)**2
        return (e[:,:,:12]*valid[:,:,None]).sum()/(valid.sum()*12)
    l,gr=jax.value_and_grad(loss)(p)
    return l,gr,means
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
        with np.load(path.with_suffix('.npz')) as d:
            a=d['a']
            data[task,i]=(np.load(path.with_suffix('.npy'),mmap_mode='r'),d['s'],str(d['lang']),a)
            pool.extend((task,i,t) for t in range(len(a)))
    pools.append(pool)
    print(task,len(pool))
def stream(pool):
    while True:
        for i in rng.permutation(len(pool)):yield pool[i]
streams=list(map(stream,pools))
start=time.time()
digest=hashlib.sha256()
for step in range(1,5001):
    losses=[];gates=[]
    for j in range(acc):
        rows=[]
        for k in range(B):
            task,i,t=next(streams[((step-1)*8+j*B+k)%5])
            digest.update(f'{task} {i} {t}\n'.encode())
            im,s,lang,a=data[task,i]
            idx=t+np.arange(50)
            rows.append((im[t],s[t],lang,a[np.minimum(idx,len(a)-1)],idx<len(a)))
        im,s,lang,a,valid=zip(*rows)
        l,gr,means=grad(p,teacher,language,f,obs(np.stack(im),s,lang),norm(a,'actions'),jax.random.key(23+step*acc+j),np.stack(valid))
        total=gr if not j else add(total,gr)
        losses.append(l);gates.append(means)
    p,st,gn=update(p,st,total)
    assert np.isfinite(float(gn))
    if step<=5 or step%25==0:print('step',step,round(time.time()-start,2),np.mean(losses),float(gn),np.mean(gates,0).round(3))
    if step%1000==0:
        tmp=dest/'save.tmp'
        weights=nnx.State.merge(p,language).to_pure_dict()
        tmp.write_bytes(serialization.to_bytes(weights))
        restored=serialization.msgpack_restore(tmp.read_bytes())
        assert jax.tree.structure(weights)==jax.tree.structure(restored)
        assert all(np.array_equal(x,y) for x,y in zip(jax.tree.leaves(weights),jax.tree.leaves(restored)))
        tmp.replace(dest/f'{step}.msgpack')
        print('SAVED',step,digest.hexdigest())
print('TRAIN_COMPLETE')
