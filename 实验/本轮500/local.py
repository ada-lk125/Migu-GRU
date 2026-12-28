"""每条路径分别寻找最相关的词组，与语义向量合分。加强多项正例损失。"""
from .train import *
from torch import nn
from torch.nn import functional as F
from GRU.预处理 import clean,encode
from torch.nn.utils.rnn import pad_sequence
voc={c:i+2 for i,c in enumerate(sorted(set(''.join(map(clean,txt(train))))))}
class Local(nn.Module):
 def __init__(self):
  super().__init__()
  self.table=nn.Embedding(len(voc)+2,64,padding_idx=0)
  self.body=nn.Sequential(nn.Conv1d(64,128,3,padding=1),nn.GELU(),nn.Conv1d(128,128,3,padding=1),nn.GELU())
  self.head=nn.Conv1d(128,80,1)
  self.global_=nn.Sequential(nn.Linear(640,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.2),nn.Linear(192,80))
 def forward(self,q,x):
  tokens=pad_sequence(q,batch_first=True)
  def conv(h,layer):
   window=F.pad(h,(0,0,1,1)).unfold(1,3,1).reshape(h.size(0),h.size(1),-1)
   return F.gelu(F.linear(window,layer.weight.flatten(1),layer.bias))
  h=conv(conv(F.dropout(self.table(tokens),.15,self.training),self.body[0]),self.body[2])
  local=F.linear(h,self.head.weight[:,:,0],self.head.bias).masked_fill(tokens[:,:,None]==0,-100).amax(1)
  return local+self.global_(F.dropout(x,.18,self.training))
def weights(s):return W/f'局部{s}.pt'
def embed():
 x=features();return x[:n].mean(0),x[:n].std(0).clamp_min(.002)
@torch.no_grad()
def infer(net,x,seq):
 net.eval()
 return torch.cat([net(seq[i:i+100],x[i:i+100]).sigmoid() for i in range(0,len(seq),100)]).numpy()
def fitloc(s):
 torch.manual_seed(s)
 x=features();mu,sd=embed();x=(x-mu)/sd
 seq=[encode(q,voc) for q in txt(rows)]
 net=Local();opt=torch.optim.AdamW(net.parameters(),lr=.0025);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,14,eta_min=.0003)
 A=torch.from_numpy(g).float()
 for ep in range(14):
  print(s,ep,flush=True);net.train()
  for b in torch.randperm(n).split(128):
   opt.zero_grad();z=net([seq[i] for i in b],x[b]);Y=A[b];zero=z[:,:1]*0
   def lse(z):return torch.logsumexp(torch.cat([z,zero],1),1)
   loss=(lse(z-1000*Y)+lse(-z-1000*(1-Y))*(1+.7*(Y.sum(1)>1))).mean()
   loss.backward();nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
  sch.step()
 torch.save(dict(state=net.state_dict(),voc=voc,mu=mu,sd=sd),weights(s))
 print(s,metrics(g[v],decode(infer(net,x[v],seq[n:]))),flush=True)
def predict(q,x):
 out=[]
 for s in SEEDS:
  w=torch.load(weights(s),weights_only=True);net=Local();net.load_state_dict(w['state'])
  out.append(infer(net,(x-w['mu'])/w['sd'],[encode(t,w['voc']) for t in q]))
 return np.mean(out,0)
if __name__=='__main__':
 torch.set_num_threads(1)
 for s in SEEDS:fitloc(s)
