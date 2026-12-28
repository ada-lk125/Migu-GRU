from .train import *
from torch import nn
from torch.nn import functional as F
import hashlib
def neighbor(x,X,Y):
 out=[]
 for b in x.split(256):
  w,i=(b@X.T).topk(12)
  out.append(((w*65).softmax(1)[:,:,None]*Y[i]).sum(1))
 return torch.cat(out).numpy()
def pack(a,b,c,d,e):
 h=np.stack([a,b,c],axis=-1)
 top=h.max(1,keepdims=True)
 rel=h/(top+1e-5)
 scale=(d[:,None]+e[:,None])/2
 return np.concatenate((h,rel,h*scale[:,:,None],h**2),2)
def meta():
 return nn.Sequential(nn.Linear(12,12),nn.Tanh(),nn.Linear(12,1))
def learn():
 X=features();Y=torch.tensor(g).float()
 fold=np.array([r['fold'] if 'fold' in r else int(hashlib.sha256(r['template'].encode()).hexdigest(),16)%3 for r in train])
 z=np.empty((n,80,12),np.float32)
 for k in range(3):
  u=np.where(fold!=k)[0];o=np.where(fold==k)[0]
  a,d,_=fit(X,g,u,o,42,'lse')
  b,e,_=fit(X,g,u,o,42,'joint')
  c=neighbor(X[o],X[u],Y[u])
  z[o]=pack(a,b,c,d,e)
  print(k,len(u),len(o),flush=True)
 torch.manual_seed(42)
 m=meta();opt=torch.optim.AdamW(m.parameters(),lr=.015)
 Z=torch.tensor(z)
 for ep in range(12):
  for i in torch.randperm(n).split(128):
   loss=F.binary_cross_entropy_with_logits(m(Z[i]).squeeze(-1),Y[i])
   opt.zero_grad();loss.backward();opt.step()
 torch.save(m.state_dict(),W/'融合.pt')
if __name__=='__main__':learn()
