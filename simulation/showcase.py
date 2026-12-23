from mugcheck import *
import hashlib,subprocess
task=D.parent.name
base=Path('finalrun/eval/1000')
out=Path('showcase')
out.mkdir(exist_ok=True)
ff=next(Path('compare/libs/imageio_ffmpeg/binaries').glob('ffmpeg-linux*'))
paths=[p for p in base.glob(task+'-40?') if (p/'result').read_text().strip().endswith(' 1')]
for p in sorted(paths,key=lambda f:np.load(f/'trace.npy').shape[0]):
    i=int(p.name.split('-')[-1])
    a=np.load(p/'trace.npy')
    assert (p/'model.sha').read_text()==json.load(open('finalrun/results.json'))['sha']
    e=make(True)
    assert type(e).__name__==task
    d=episode(i)
    restore(e,d)
    e.sim.reset()
    ob=reset_at(e,d,0)
    r=e.robots[0]
    r.gripper['right'].current_action[:]=0
    r.composite_controller.update_state()
    r.composite_controller.reset()
    e.timestep=0
    e.done=False
    assert np.allclose(state(ob),d['s'][0],atol=1e-4)
    tmp=out/(task+'.tmp.mp4')
    enc=subprocess.Popen([str(ff),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x380','-r','20','-i','-','-c:v','libx264','-threads','2','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    for j,act in enumerate(a,1):
        e.step(act.copy())
        frame=np.full((380,960,3),(15,23,38),np.uint8)
        for u,k in enumerate([0,1,2]):
            frame[44:364,u*320:(u+1)*320]=e.sim.render(camera_name=names[k],width=320,height=320)[::-1]
        cv2.putText(frame,task+'    /    '+str(i),(15,29),0,.63,(239,244,249),1,16)
        cv2.putText(frame,'DNRG    |    pi0.5    /    1k    /    REPLAY',(536,29),0,.57,(87,220,201),1,16)
        frame[368:373,:int(j*960/len(a))]=(87,220,201)
        enc.stdin.write(frame.tobytes())
        if e._check_success():break
    enc.stdin.close()
    assert enc.wait()==0
    ok=bool(e._check_success())
    e.close()
    print('REPLAY',p,j,len(a),ok,flush=True)
    if ok:
        tmp.replace(out/(p.name+'.mp4'))
        break
