from mugcheck import *
import time
def roll(e,i,local,side,folder):
    task=os.environ['EXPECTED_TASK']
    meta=json.loads((D/'extras/dataset_meta.json').read_text())
    assert D.parent.name==task==meta['env']==meta['env_args']['env_kwargs']['env_name']==type(e).__name__,(D,task,type(e))
    d=episode(i)
    print('VERIFIED',task,i,D,d['meta']['lang'],flush=True)
    restore(e,d)
    t=0
    limit=500
    off=[0.,0.]
    e.sim.reset()
    ob=reset_at(e,d,0)
    r=e.robots[0]
    r.gripper['right'].current_action[:]=0
    r.composite_controller.update_state()
    r.composite_controller.reset()
    e.timestep=0
    e.done=False
    assert np.allclose(state(ob),d['s'][t],atol=1e-4)
    trace=[]
    for k in range(limit):
        if k%5==0:
            np.savez(folder/'q.tmp.npz',images=view(e),s=state(ob),lang=d['meta']['lang'],seed=i*1000+k)
            (folder/'q.tmp.npz').replace(folder/'q.npz')
            for _ in range(30000):
                if (folder/'a.npy').exists():break
                time.sleep(.01)
            plan=np.load(folder/'a.npy')
            (folder/'a.npy').unlink()
            assert np.isfinite(plan).all()
        a=plan[k%5].copy()
        trace.append(a.copy())
        ob,_,done,_=e.step(a)

        if e._check_success():break
        if done:break
    ok=e._check_success()

    np.save(folder/'trace.npy',trace)
    print('OUTCOME',i,local,side,k+1,int(ok),flush=True)
if __name__=='__main__':
    e=make(True)
    try:roll(e,int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
    finally:e.close()
