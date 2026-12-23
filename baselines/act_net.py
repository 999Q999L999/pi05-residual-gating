import torch,torch.nn as nn,torchvision,numpy as np
from pathlib import Path
tasks='CoffeeSetupMug OpenDrawer CloseFridge TurnOnSinkFaucet PickPlaceCounterToCabinet'.split()
class ACT(nn.Module):
    def __init__(self):
        super().__init__()
        r=torchvision.models.resnet18(norm_layer=torchvision.ops.FrozenBatchNorm2d)
        r.load_state_dict(torch.load('compare/resnet18.pth',map_location='cpu',weights_only=True))
        self.cnn=nn.Sequential(*list(r.children())[:-2])
        d=256
        self.proj=nn.Linear(512,d)
        self.state=nn.Linear(16,d)
        self.act=nn.Linear(12,d)
        self.task=nn.Embedding(5,d)
        self.visionpos=nn.Parameter(torch.randn(1,150,d)*.1)
        self.pos=nn.Parameter(torch.randn(1,52,d)*.1)
        self.queries=nn.Parameter(torch.randn(1,50,d)*.1)
        enc=lambda n:nn.TransformerEncoder(nn.TransformerEncoderLayer(d,8,1024,batch_first=True,norm_first=True),n,nn.LayerNorm(d),enable_nested_tensor=False)
        self.posterior=enc(3)
        self.gauss=nn.Linear(d,64)
        self.latent=nn.Linear(32,d)
        self.encoder=enc(4)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,8,1024,batch_first=True,norm_first=True),4,nn.LayerNorm(d))
        self.out=nn.Linear(d,12)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]))
        self.register_buffer('std',torch.tensor([.229,.224,.225]))
    def forward(self,im,s,t,a=None,mask=None):
        b=len(s)
        x=((im.flatten(0,1).float()/255-self.mean)/self.std).permute(0,3,1,2)
        v=self.proj(self.cnn(x).permute(0,2,3,1).reshape(b,147,512))
        st=self.state(s)[:,None]; task=self.task(t)[:,None]
        z=s.new_zeros(b,32); kl=0
        if a is not None:
            tok=torch.cat([task,st,self.act(a)],1)+self.pos
            h=self.posterior(tok,src_key_padding_mask=nn.functional.pad(~mask,(2,0)))[:,0]
            mu,lv=self.gauss(h).float().chunk(2,-1)
            lv=lv.clamp(-10,8)
            kl=.5*(lv.exp()+mu.square()-1-lv).sum(-1).mean()
            z=mu+torch.randn_like(mu)*(.5*lv).exp()
        memory=self.encoder(torch.cat([task,st,self.latent(z)[:,None],v],1)+self.visionpos)
        return self.out(self.dec(self.queries.expand(b,-1,-1),memory)),kl
