"""Frozen policy residual agreement on the 5-action replanning grid."""
from adapter import *
from flax import serialization
from pathlib import Path
GROUPS=((0,3),(3,6),(6,7),(7,10),(11,12))
def consensus(r1,r2,valid):
    # symmetric, no gradients through the teacher; 10 disjoint 5-step windows
    b=r1.shape[0]
    mask=valid.reshape(b,10,5,1)
    gate=jnp.zeros_like(r1)
    averages=[]
    for start,end in GROUPS:
        x,y=[v[:,:,start:end].reshape(b,10,5,end-start)*mask for v in (r1,r2)]
        w=jnp.clip((2*x*y).sum((2,3))/((x*x+y*y).sum((2,3))+1e-6),0.,1.)
        gate=gate.at[:,:,start:end].set(jnp.repeat(w,5,axis=1)[:,:,None])
        averages.append(w[:,0].mean())
    return gate*valid[:,:,None],jnp.stack(averages)

def prefix(m,o):
    x,mask,ar=m.embed_prefix(o)
    _,cache=m.PaliGemma.llm([x,None],mask=pi0.make_attn_mask(mask,ar),positions=jnp.cumsum(mask,axis=1)-1)
    return cache,mask

def velocity(m,o,ctx,x,t):
    cache,mask=ctx
    s,sm,sa,c=m.embed_suffix(o,x,t)
    att=jnp.concatenate([jnp.broadcast_to(mask[:,None,:],(x.shape[0],sm.shape[1],mask.shape[1])),pi0.make_attn_mask(sm,sa)],axis=-1)
    pos=mask.sum(1,keepdims=True)+sm.cumsum(1)-1
    (_,out),_=m.PaliGemma.llm([None,s],mask=att,positions=pos,kv_cache=cache,adarms_cond=[None,c])
    return m.action_out_proj(out[:,-50:]).astype(jnp.float32)

def supervised_target(m,o,a,key,valid):
    k0,k1,kt=jax.random.split(key,3)
    o=model.preprocess_observation(k0,o,train=True)
    ctx=prefix(m,o)
    t=jax.random.beta(kt,1.5,1.,a.shape[:1])*.999+.001
    def predict(k):
        z=jax.random.normal(k,a.shape)
        x=a+t[:,None,None]*(z-a)
        v=velocity(m,o,ctx,x,t)
        return x,v,z-a-v
    x,v,r=predict(k1)
    _,_,r2=predict(jax.random.fold_in(k1,1))
    gate,means=consensus(r,r2,valid)
    # protect the unexecuted part with a leave-the-teacher-unchanged target
    weight=jnp.where(jnp.arange(50)<5,1.,.25)[None,:,None]
    target=v+gate*r*weight
    return o,ctx,x,t,jax.lax.stop_gradient(target),means

def tests():
    r=jnp.ones((2,50,32));valid=jnp.ones((2,50)).at[0,2:].set(0)
    g,_=consensus(r,r,valid)
    assert float(g[0,0,0])>.999 and not np.any(np.asarray(g[0,2:]))
    assert not np.any(np.asarray(g[:,:,10])) and not np.any(np.asarray(g[:,:,12:]))
    assert not np.any(np.asarray(consensus(r,-r,valid)[0]))
    assert np.isclose(float(consensus(r,2*r,valid)[0][1,0,0]),.8)
    print('gate tests passed')
if __name__=='__main__':tests()
