import csv,json,math,hashlib
from pathlib import Path
root=Path('action_only')
r=json.loads((root/'results.json').read_text())
m=r['trained_candidate']
assert hashlib.sha256((root/f'{m}.msgpack').read_bytes()).hexdigest()==r['sha']
rows=list(csv.DictReader(open('six_test.csv')))
assert len(rows)==len(set((x['task'],x['episode']) for x in rows))==50
y=[]
for row in rows:
    t,i=row['task'],int(row['episode'])
    idx,j=r['test_ids'].index(i),r['tasks'].index(t)
    d=root/'eval'/str(m)/f'{t}-{i}'
    assert (d/'model.sha').read_text()==r['sha']
    a=int((d/'result').read_text().splitlines()[-1].split()[-1])
    assert r['candidate'][idx][j]==a and int(row['pi05'])==r['reference'][idx][j]
    y.append(a)
    row['action_only_'+str(m)]=a
assert sum(y)==r['trained_count']
for t in r['tasks']:
    print(t,sum(a for a,row in zip(y,rows) if row['task']==t))
for k in ('pi05','lora2000','dual1000'):
    w=sum(a>int(row[k]) for a,row in zip(y,rows))
    l=sum(a<int(row[k]) for a,row in zip(y,rows))
    n=w+l
    print('action only vs',k,w,l,min(1.,2*sum(math.comb(n,i) for i in range(min(w,l)+1))/2**n))
with open('seven_test.csv','w',newline='') as f:
    out=csv.DictWriter(f,fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
print('COMPLETE',m,sum(y))
