from .train import *
from 实验.进阶.表征 import encoder,enc
def qvec(texts):
 tok,net=encoder('千问')
 net.half()
 return torch.from_numpy(enc(net,tok,texts,'千问',True,32)[:,0]).half().float()
if __name__=='__main__':
 f=W/'千问.npy'
 if not f.exists():
  z=qvec(txt(rows))
  np.save(f,z.numpy())
 x=torch.from_numpy(np.load(f))
 for s in SEEDS:
  pp,_,w=fit(x,g,np.arange(n),v,s,'lse')
  torch.save(w,W/f'千问{s}.pt')
  print(s,metrics(g[v],decode(pp)),flush=True)
