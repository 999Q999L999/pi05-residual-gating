from pilot import *
from scipy.spatial.transform import Rotation
def init(e,d,t,off):
    e.sim.reset()
    ob=reset_at(e,d,t)
    j=e.objects['obj'].joints[0]
    q=e.sim.data.get_joint_qpos(j).copy()
    q[:2]+=off
    e.sim.data.set_joint_qpos(j,q)
    e.sim.forward()
    r=e.robots[0]
    g=r.gripper['right']
    g.current_action=np.zeros_like(g.current_action)
    for a in d['a'][:t,6]:g.format_action(np.array([a]))
    r.composite_controller.update_state()
    r.composite_controller.reset()
    e.timestep=0
    e.done=False
    return ob
def pos(e):
    return e.sim.data.get_body_xpos(e.objects['obj'].root_body).copy()
def test(e,i):
    d=episode(i)
    restore(e,d)
    a=d['a']
    ts=np.flatnonzero(np.diff(a[:,6]>0))+1
    if len(ts)!=2 or ts[0]<20 or ts[1]-ts[0]<35:return
    t=ts[0]-15
    ob=init(e,d,t,[0,0])
    print('state',i,t,np.abs(state(ob)-d['s'][t]).max(),pos(e))
    axis=Rotation.from_quat(state(ob)[10:14]).as_matrix()[:2,1]
    for dx in [0,-.035,.035]:
        row=[]
        for u in ([0] if not dx else [-.4,-.2,0,.2,.4]):
            init(e,d,t,axis*dx)
            z=pos(e)[2]
            b=a[t:t+50].copy()
            b[:5,1]=np.clip(b[:5,1]+u,-1,1)
            for act in b:e.step(act.copy())
            row.append(round(float(pos(e)[2]-z),3))
        print('height',i,dx,row,flush=True)
if __name__=='__main__':
    e=make(False)
    for i in map(int,sys.argv[1:]):test(e,i)
    e.close()
