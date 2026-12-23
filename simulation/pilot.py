from probe import *
import sys,cv2
from handoff import select_pair
from robocasa.utils import object_utils as OU
def start(e,d,t,offset):
    e.sim.reset()
    ob=reset_at(e,d,t)
    j=e.objects['bowl2'].joints[0]
    p=e.sim.data.get_joint_qpos(j).copy()
    p[:2]+=offset
    e.sim.data.set_joint_qpos(j,p)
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
def view(e):
    return np.stack([cv2.resize(e.sim.render(camera_name=n,width=256,height=256)[::-1],(224,224)) for n in names])
def state(ob):
    return np.concatenate([ob['robot0_'+n] for n in ['base_to_eef_pos','base_to_eef_quat','base_pos','base_quat','gripper_qpos']])
def run(e,d,t,off,acts,steps):
    start(e,d,t,off)
    for a in acts[:steps]:e.step(a.copy())
    pos=positions(e)
    ok=OU.check_obj_in_receptacle(e,'bowl1','bowl2') and pos[0,2]>pos[1,2] and all(OU.check_obj_upright(e,n,25) for n in ('bowl1','bowl2'))
    return int(ok),pos
def pilot(idx):
    e=make(True)
    d=episode(idx)
    restore(e,d)
    a=d['a']
    release=np.where(np.diff((a[:,6]>0).astype(int))<0)[0][0]+1
    t=release-20
    ob=start(e,d,t,[0,0])
    print('start',positions(e),state(ob),d['s'][t],e.robots[0].composite_controller._action_split_indexes)
    print('images',view(e).shape)
    for x in [0,-.05,.05]:
        for u in [0,-.4,-.2,.2,.4,0]:
            b=a[t:t+50].copy()
            b[:5,1]+=u
            ok,pos=run(e,d,t,[x,0],b,43)
            print(x,u,ok,pos.round(4).tolist())
    e.close()
if __name__=='__main__':pilot(int(sys.argv[1]))
