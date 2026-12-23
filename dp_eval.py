import robomimic.utils.torch_utils as tu
tu.lr_scheduler_from_optim_params=lambda *args,**kwargs:None
from compare_runner import *
import torch,dill,hydra
from omegaconf import OmegaConf
from transformers import AutoTokenizer,CLIPTextModelWithProjection
torch.set_num_threads(2)
OmegaConf.register_new_resolver('eval',eval,replace=True)
ck,=Path('data/compare/diffusion_policy').glob('*/*/*.ckpt')
payload=torch.load(ck,pickle_module=dill,map_location='cpu',weights_only=False)
cfg=payload['cfg']
net=hydra.utils.instantiate(cfg.policy)
key='ema_model' if cfg.training.use_ema else 'model'
net.load_state_dict(payload['state_dicts'][key],strict=True)
del payload
net.eval().cuda()
print('Loaded',key)
tok=AutoTokenizer.from_pretrained('compare/clip')
clip=CLIPTextModelWithProjection.from_pretrained('compare/clip').eval()
emb={}
@torch.inference_mode()
def predict(folder,im,s,lang,seed):
    if lang not in emb:
        emb[lang]=clip(**tok(lang,padding='max_length',return_tensors='pt')).text_embeds[0].numpy()
    d=dict(robot0_base_to_eef_pos=s[:3],robot0_base_to_eef_quat=s[3:7],robot0_gripper_qpos=s[-2:],lang_emb=emb[lang])
    for k,x in zip(('agentview_left','eye_in_hand','agentview_right'),im):
        d['robot0_'+k+'_image']=x.transpose(2,0,1).astype('f')/255.
    obs={k:torch.as_tensor(np.stack([v[:len(v)//2],v[len(v)//2:]])[None],device='cuda',dtype=torch.float32) for k,v in d.items()}
    torch.manual_seed(seed)
    return net.predict_action(obs)['action'][0].cpu().numpy()

