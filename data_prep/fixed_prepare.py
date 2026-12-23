from probe import *
import cv2,sys,probe,time
cv2.setNumThreads(1)
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
reference=json.load(open(D/'meta/modality.json'))
for task in tasks:
    root=Path('fixed')/task
    while not (root/'verified').exists():time.sleep(5)
    probe.D=root/'lerobot'
    info=json.load(open(probe.D/'meta/info.json'))
    assert info['total_episodes']>=430 and info['fps']==20
    schema=json.load(open(probe.D/'meta/modality.json'))
    for k in ['state','action','video']:assert schema[k]==reference[k],(task,k)
    for i in range(int(sys.argv[1]),100,6):
        dst=root/f'{i}.npy'
        if dst.exists():continue
        d=episode(i)
        n=len(d['a'])
        assert d['s'].shape==(n,16) and d['a'].shape==(n,12) and np.isfinite(d['a']).all() and np.isfinite(d['s']).all()
        tmp=dst.with_suffix('.tmp')
        im=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(n,3,224,224,3))
        for c,name in enumerate(names):
            v=cv2.VideoCapture(str(next(probe.D.glob(f'videos/*/*{name}/episode_{i:06d}.mp4'))),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            for t in range(n):
                ok,x=v.read()
                assert ok,(task,i,t)
                im[t,c]=cv2.resize(x[:,:,::-1],(224,224))
            v.release()
        del im
        np.savez(root/f'{i}.npz',a=d['a'],s=d['s'],lang=d['meta']['lang'])
        tmp.replace(dst)
        print(task,i,n)
