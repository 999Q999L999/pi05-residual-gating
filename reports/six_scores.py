from pathlib import Path
import numpy as np,csv
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
models=['act5000','dp','pi0','pi05','lora2000','dual1000']
dirs=[Path('compare/eval')/m for m in models[:3]]+[Path(s) for s in ('fixed/checked_evals/0','control_test/eval/2000','finalrun/eval/1000')]
rows=[]
for t in tasks:
    for i in range(400,410):
        row=[t,i]
        for folder in dirs:
            dst=folder/f'{t}-{i}'
            if not dst.exists():
                row.append(None)
                continue
            lines=(dst/'result').read_text().splitlines()
            assert any(l.startswith(f'VERIFIED {t} {i} ') for l in lines)
            tag,idx,l,s,n,y=lines[-1].split()
            assert tag=='OUTCOME' and int(idx)==i and l==s=='0' and y in ('0','1')
            a=np.load(dst/'trace.npy')
            assert a.shape==(int(n),12) and np.isfinite(a).all()
            row.append(int(y))
        rows.append(row)
for m,values in zip(models,list(zip(*rows))[2:]):
    print(m,50-values.count(None),sum(v or 0 for v in values))
if all(None not in row for row in rows):
    with open('six_test.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['task','episode']+models)
        w.writerows(rows)
    print('SIX_COMPLETE')
