from pathlib import Path
r=Path('checked_roll.py').read_text().replace('    trace=[]','''    trace=[]
    def capture():
        return np.stack([e.sim.render(camera_name=n,width=256,height=256)[::-1] for n in names]),state(ob).copy()
    prev=capture()''').replace('        if k%5==0:', '''        if k%5==4:prev=capture()
        if k%5==0:
            cur=capture()''').replace('images=view(e),s=state(ob)','images=np.stack([prev[0],cur[0]]),s=np.stack([prev[1],cur[1]])')
Path('dp_roll.py').write_text(r)
s=Path('assess_final.py').read_text().replace("'py/bin/python','-u','checked_roll.py'","'py/bin/python','-u','dp_roll.py'").replace('with lock:answer(folder,lambda key,o:sample(weights,f,key,o))','with lock:answer(folder,None)')
Path('dp_assess.py').write_text(s)
Path('dp_runner.py').write_text(Path('compare_runner.py').read_text().replace('import assess_final as e','import dp_assess as e'))
s=Path('dp_eval.py').read_text().replace('from compare_runner','from dp_runner').replace('pos=s[:3]','pos=s[:,:3]').replace('quat=s[3:7]','quat=s[:,3:7]').replace('qpos=s[-2:],lang_emb=emb[lang]','qpos=s[:,-2:],lang_emb=np.stack([emb[lang]]*2)').replace('eye_in_hand\',\'agentview_right\'),im)',"eye_in_hand','agentview_right'),im.swapaxes(0,1))").replace('transpose(2,0,1)','transpose(0,3,1,2)').replace('np.stack([v[:len(v)//2],v[len(v)//2:]])','v')
Path('dp_test.py').write_text(s+"\nrun('dp',Path('compare/dp.sha').read_text().split()[0],predict)\n")
