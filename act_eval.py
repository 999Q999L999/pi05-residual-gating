from act_net import *
from compare_runner import run,hashlib
torch.set_num_threads(2)
net=ACT()
path=Path('compare/act5000.pt')
net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
net.cuda().eval()
with np.load('compare/act_stats.npz') as d:
    sm,ss,am,ast=[d[k] for k in ('sm','ss','am','ast')]
@torch.inference_mode()
def predict(folder,im,s,lang,seed):
    task,=[l.split()[1] for l in (folder/'result').read_text().splitlines() if l.startswith('VERIFIED ')]
    args=[torch.as_tensor(x,device='cuda')[None] for x in (im,((s-sm)/ss).astype('f'),tasks.index(task))]
    return net(*args)[0][0].cpu().numpy()*ast+am
run('act5000',hashlib.sha256(path.read_bytes()).hexdigest(),predict)
