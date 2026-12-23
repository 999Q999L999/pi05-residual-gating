from pathlib import Path
import numpy as np,os,sys,hashlib
def run(name,fingerprint,predict):
    import assess_final as e
    e.precheck()
    e.mode=name
    e.root=Path('compare')
    e.fingerprint=fingerprint
    def answer(folder,unused):
        q=folder/'q.npz'
        with np.load(q) as d:
            a=np.asarray(predict(folder,d['images'],d['s'],str(d['lang']),int(d['seed'])),dtype='float32')[:5,:12].copy()
        assert a.shape==(5,12) and np.isfinite(a).all()
        a[:,[6,11]]=np.where(a[:,[6,11]]<.5,-1.,1.)
        q.unlink()
        np.save(folder/'a.tmp.npy',a)
        (folder/'a.tmp.npy').replace(folder/'a.npy')
    e.answer=answer
    with e.ThreadPoolExecutor(6) as pool:
        x=np.array(list(pool.map(e.job,[(s,i) for i in e.test for s in e.tasks]))).reshape(-1,5)
    print('COMPLETE',name,x.sum(0),x.sum(),flush=True)
if __name__=='__main__':
    import jax,dataclasses
    from openpi.training import config
    from openpi.policies import policy_config
    from openpi.shared import download
    from unittest.mock import patch
    ck=Path('data/compare/pi0/pi0_robocasa_pretrain_human300/multitask_learning/75000').resolve()
    cfg=config.get_config('pi0_robocasa_pretrain_human300')
    cfg=dataclasses.replace(cfg,data=dataclasses.replace(cfg.data,data_dirs=[]))
    orig=download.maybe_download
    with patch.object(download,'maybe_download',side_effect=lambda url,*a,**k: Path('tmp/tokenizer') if 'paligemma_tokenizer' in str(url) else orig(url,*a,**k)):
        p=policy_config.create_trained_policy(cfg,str(ck))
    def predict(folder,im,s,lang,seed):
        noise=np.asarray(jax.random.normal(jax.random.key(seed),(50,32)))
        return p.infer({'observation/state':s,'observation/image':im[0],'observation/wrist_image':im[1],'observation/right_image':im[2],'prompt':lang},noise=noise)['actions']
    run('pi0',hashlib.sha256((ck/'params/manifest.ocdbt').read_bytes()).hexdigest(),predict)
