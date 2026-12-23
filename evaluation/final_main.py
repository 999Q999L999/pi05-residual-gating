"""Fixed validation selection and paired test of one trained candidate."""
import assess_final as ev
import math,json
import numpy as np
def record(name,data):
    dst=ev.root/name
    if dst.exists():
        assert json.loads(dst.read_text())==data
    else:
        tmp=dst.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2)+'\n')
        tmp.replace(dst)
ev.precheck()
ev.g,ev.p,ev.f=ev.build()
ev.sample=ev.jax.jit(lambda p,f,key,o:ev.nnx.merge(ev.g,p,f).sample_actions(key,o))
val={0:ev.reference(0,ev.validation)}
for step in range(1000,5001,1000):
    val[step]=ev.run(step,ev.validation)
scores={k:int(a.sum()) for k,a in val.items()}
pick=max(range(1000,5001,1000),key=scores.get)
deploy=max(scores,key=scores.get)
selection=dict(tasks=ev.tasks,validation_ids=list(ev.validation),test_ids=list(ev.test),
               val_by_task={str(k):a.sum(0).tolist() for k,a in val.items()},
               trained_candidate=pick,including_step0=deploy,sha=ev.sha(ev.root/f'{pick}.msgpack'))
record('selection.json',selection)
print('SELECTED',selection,flush=True)
y=ev.run(pick,ev.test)
assert ev.fingerprint==selection['sha']
b=ev.reference(0,ev.test)
d=y-b
w=int((d>0).sum())
l=int((d<0).sum())
n=w+l
sign_p=min(1.,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n)
result=dict(**selection,reference=b.tolist(),candidate=y.tolist(),reference_count=int(b.sum()),
            trained_count=int(y.sum()),n=int(y.size),delta_pp=round(float(d.mean()*100),2),
            paired_wins=w,paired_losses=l,exact_sign_p=sign_p,
            selected_count=int((y if deploy else b).sum()),panel='Previously used V1 scenes')
record('results.json',result)
print('FINAL_COMPLETE',result,flush=True)
