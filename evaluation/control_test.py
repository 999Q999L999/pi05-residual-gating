import assess_final as e
import json, csv
import numpy as np
from pathlib import Path
e.precheck()
e.root=Path('control_test')
e.root.mkdir(exist_ok=True)
m=2000
w=Path('fixed/2000.msgpack').resolve()
digest='621511c5edc8a62a362fe9af780c780be370501d8acb657f54110bef9dcfc9c4'
assert e.sha(w)==digest
link=e.root/w.name
if not link.exists():link.symlink_to(w)
assert link.resolve()==w
prev=json.loads(Path('finalrun/results.json').read_text())
assert prev['tasks']==e.tasks and prev['test_ids']==list(e.test)
ref=e.reference(0,e.test)
ours=np.array(prev['candidate'])
assert np.array_equal(ref,prev['reference'])
for i,row in zip(e.test,ours):
    for t,y in zip(e.tasks,row):
        d=Path('finalrun/eval/1000')/f'{t}-{i}'
        assert e.read_result(d,t,i)==y and (d/'model.sha').read_text()==prev['sha']
e.g,e.p,e.f=e.build()
e.sample=e.jax.jit(lambda p,f,key,o:e.nnx.merge(e.g,p,f).sample_actions(key,o))
control=e.run(m,e.test)
assert e.fingerprint==digest
with (e.root/'test_only.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['task','episode','base','ordinary_lora_2000','dual_noise_1000'])
    for j,t in enumerate(e.tasks):
        for k,i in enumerate(e.test):
            writer.writerow([t,i,ref[k,j],control[k,j],ours[k,j]])
print('TEST_COMPLETE',ref.sum(),control.sum(),ours.sum(),flush=True)
