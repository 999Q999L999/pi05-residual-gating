from pathlib import Path
import os,json
import jax,jax.numpy as jnp,numpy as np
from flax import nnx,traverse_util
import optax
from openpi.models import pi0_config,model,pi0,tokenizer
from openpi.shared import nnx_utils
from unittest.mock import patch
from handoff import interval_loss
ck=Path(os.environ['CK'])
stats=json.load(open(ck/'assets/norm_stats.json'))['norm_stats']
with patch.object(tokenizer.download,'maybe_download',return_value=Path('tmp/tokenizer')):
    tok=tokenizer.PaligemmaTokenizer(200)
def norm(x,k):
    x=np.asarray(x,np.float32)
    y=np.zeros((*x.shape[:-1],32),np.float32)
    y[...,:x.shape[-1]]=x
    return ((y-np.array(stats[k]['mean']))/(np.array(stats[k]['std'])+1e-6)).astype('f')
def obs(images,states,prompts):
    s=norm(states,'state')
    ids,masks=zip(*(tok.tokenize(str(p),v) for p,v in zip(prompts,s)))
    keys=['base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb']
    return model.Observation.from_dict(dict(image={k:images[:,i] for i,k in enumerate(keys)},image_mask={k:np.ones(len(s),bool) for k in keys},state=s,tokenized_prompt=np.stack(ids).astype('i'),tokenized_prompt_mask=np.stack(masks).astype(bool)))
def build():
    cfg=pi0_config.Pi0Config(pi05=True,max_token_len=200,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora')
    weights=traverse_util.flatten_dict(model.restore_params(ck/'params',dtype=jnp.bfloat16))
    abstract=nnx.eval_shape(cfg.create,jax.random.key(1))
    rng=np.random.default_rng(7)
    for path,x in traverse_util.flatten_dict(nnx.state(abstract).to_pure_dict()).items():
        if 'lora' in '/'.join(path):
            weights[path]=jnp.asarray(rng.normal(0,.01,x.shape).astype('f') if path[-1].endswith('_a') else np.zeros(x.shape,'f'))
    m=cfg.load(traverse_util.unflatten_dict(weights),remove_extra_params=False)
    g,p,f=nnx.split(m,nnx_utils.PathRegex('.*lora.*'),...)
    print('adapter params',sum(x.size for x in jax.tree.leaves(p)))
    return g,p,f
def loss(m,o,a,key,axis,lo,hi,paired,weight):
    k1,k2=jax.random.split(key)
    z=jax.random.normal(k1,a.shape)
    z=jnp.where(paired,jnp.repeat(z[:1],2,axis=0),z)
    t=jnp.where(paired,jnp.ones(2),jax.random.beta(k2,1.5,1.,(2,))*.999+.001)
    x=a+t[:,None,None]*(z-a)
    p,pm,pa=m.embed_prefix(o)
    s,sm,sa,c=m.embed_suffix(o,x,t)
    mask=jnp.concatenate([pm,sm],1)
    att=pi0.make_attn_mask(mask,jnp.concatenate([pa,sa]))
    (_,out),_=m.PaliGemma.llm([p,s],mask=att,positions=jnp.cumsum(mask,axis=1)-1,adarms_cond=[None,c])
    v=m.action_out_proj(out[:,-50:])
    reg=interval_loss(v[:1],v[1:],axis,lo,hi,jnp.ones(1),xp=jnp)
    fm=jnp.mean((v-(z-a))**2)
    return fm+weight*paired*reg,(fm,reg)
def optimizer(g,p):
    tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(5e-5))
    @jax.jit
    def step(p,f,st,*args):
        def fn(q):return loss(nnx.merge(g,q,f),*args)
        (_,metrics),grad=jax.value_and_grad(fn,has_aux=True)(p)
        upd,st=tx.update(grad,st,p)
        return optax.apply_updates(p,upd),st,metrics,optax.global_norm(grad)
    return step,tx.init(p)
if __name__=='__main__':
    g,p,f=build()
    step,st=optimizer(g,p)
    o=obs(np.zeros((2,3,224,224,3),np.uint8),np.zeros((2,16)),['test']*2)
    for i in range(3):
        p,st,metrics,gn=step(p,f,st,o,jnp.zeros((2,50,32)),jax.random.key(i),jnp.array([0.,1.]),.2,.5,i%2==0,.1)
        print(i,metrics,float(gn))
