from act_net import *
import hashlib,time
torch.manual_seed(23)
rng=np.random.default_rng(23)
net=ACT().cuda()
opt=torch.optim.AdamW([dict(params=net.cnn.parameters(),lr=1e-5),dict(params=[p for n,p in net.named_parameters() if not n.startswith('cnn.')],lr=1e-4)],weight_decay=1e-4)
data={}; pools=[]; h=hashlib.sha256()
for k,t in enumerate(tasks):
    pool=[]
    for i in range(100):
        f=Path('fixed')/t/str(i)
        with np.load(f.with_suffix('.npz')) as d:
            a=d['a'].astype('f')
            data[k,i]=(np.load(f.with_suffix('.npy'),mmap_mode='r'),d['s'].astype('f'),a)
        pool.extend((k,i,j) for j in range(len(a)))
    pools.append(iter([pool[n] for n in rng.permutation(len(pool))[:8000]]))
stats=[]
for col in (1,2):
    x=np.concatenate([r[col] for r in data.values()])
    stats.extend([x.mean(0),x.std(0).clip(.01)])
sm,ss,am,ast=stats
np.savez('compare/act_stats.npz',sm=sm,ss=ss,am=am,ast=ast)
start=time.time()
for step in range(1,5001):
    rows=[]
    for j in range(8):
        k,i,t=next(pools[((step-1)*8+j)%5])
        h.update(f'{tasks[k]} {i} {t}\n'.encode())
        im,s,a=data[k,i]
        idx=t+np.arange(50)
        rows.append((im[t],(s[t]-sm)/ss,k,(a[idx.clip(max=len(a)-1)]-am)/ast,idx<len(a)))
    im,s,k,a,mask=[torch.from_numpy(np.stack(v)).cuda() for v in zip(*rows)]
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred,kl=net(im,s,k,a,mask)
        loss=((pred-a).abs()*mask[:,:,None]).sum()/(12*mask.sum())+kl*.01
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    if step<=3 or step%100==0:print(step,float(loss),time.time()-start)
    if step%1000==0:
        print('ORDER',h.hexdigest())
        torch.save(net.state_dict(),f'compare/act{step}.pt')
print('TRAIN_COMPLETE')
