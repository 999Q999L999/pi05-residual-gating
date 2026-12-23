from pathlib import Path
import os,json,gzip
import numpy as np
import pandas as pd
D=Path(os.environ["D"])
names=['robot0_agentview_left','robot0_eye_in_hand','robot0_agentview_right']
def episode(idx):
    ep=f'episode_{idx:06d}'
    folder=D/'extras'/ep
    a=pd.read_parquet(next(D.glob('data/*/'+ep+'.parquet')))
    acts=np.stack(a.action)
    return dict(states=np.load(folder/'states.npz')['states'],a=acts[:,np.r_[5:12,0:5]],s=np.stack(a['observation.state'])[:,np.r_[7:14,0:7,14:16]],xml=gzip.open(folder/'model.xml.gz','rt').read(),meta=json.loads((folder/'ep_meta.json').read_text()))
def make(render=False):
    import robosuite,robocasa
    kw=json.loads((D/'extras/dataset_meta.json').read_text())['env_args']['env_kwargs']
    kw.update(has_renderer=False,renderer='mjviewer',has_offscreen_renderer=render,use_camera_obs=False,camera_names=names,camera_widths=256,camera_heights=256)
    return robosuite.make(**kw)
def restore(env,d):
    if hasattr(env,'set_attrs_from_ep_meta'):env.set_attrs_from_ep_meta(d['meta'])
    else:env.set_ep_meta(d['meta'])
    env.reset()
    xml=env.edit_model_xml(d['xml'])
    env.reset_from_xml_string(xml)
    env.sim.reset()
def reset_at(env,d,t):
    env.sim.set_state_from_flattened(d["states"][t])
    env.sim.forward()
    if hasattr(env,'update_state'):env.update_state()
    env._update_observables(force=True)
    return env._get_observations()
def positions(env):
    return np.array([env.sim.data.get_body_xpos(env.objects[n].root_body).copy() for n in ('bowl1','bowl2')])
if __name__=='__main__':
    import sys
    env=make()
    for idx in map(int,sys.argv[1:]):
        d=episode(idx)
        restore(env,d)
        a=d['a']
        ts=np.flatnonzero(np.diff(a[:,6]>0))+1
        print(idx,ts)
        for t in [0,*ts,len(a)-1]:
            obs=reset_at(env,d,t)
            print(t,positions(env).round(3).tolist(),env._check_success())
        print(list(obs),[env.objects[n].joints for n in ('bowl1','bowl2')])
        for t in [ts[-1]-20,ts[-1]-40]:
            reset_at(env,d,t)
            for i in range(t,len(a)):
                env.step(a[i].copy())
                if env._check_success(): break
            print("replay",t,i,env._check_success(),positions(env).round(3).tolist())
    env.close()
