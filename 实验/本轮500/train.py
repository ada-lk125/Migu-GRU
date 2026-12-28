from pathlib import Path
import torch,numpy as np,json,sys
from 实验.进阶 import 合读 as gru
from 实验.进阶.表征 import allx,textvec
from 实验.进阶.向量学习 import splits,fit,make,scores
from 实验.进阶.共用 import read,txt,y,SEEDS,LAB,metrics,decode,dump
D=Path('数据/本轮500');W=Path('候选/本轮500');O=Path('结果/本轮500')
torch.set_num_threads(2)
train=read(D/'最终训练集.jsonl');dev=read(D/'开发集.jsonl');rows=train+dev
n=len(train);v=np.arange(n,len(rows));g=y(rows);key='小鹰+'
def features():
 f=W/'emb.npy'
 if not f.exists():
  prev,ix,_=splits(-1,'审');old={r['input']:i for i,r in enumerate(prev)}
  z=allx(key)[:,0];new=[r['input'] for r in rows if r['input'] not in old]
  ex=textvec(key,new)[:,0];added=dict(zip(new,ex))
  x=torch.stack([z[old[q]] if q in old else added[q] for q in txt(rows)])
  np.save(f,x.numpy())
 return torch.from_numpy(np.load(f))
def grufit(seed):
 gru.WORK=W
 gru.splits=lambda f,ver:(rows,np.arange(n),v)
 gru.allx=lambda k:features()[:,None]
 gru.run('扩','协同',seed)
if __name__=='__main__':
 if len(sys.argv)>1:
  grufit(int(sys.argv[1]));quit()
 x=features()
 for s in SEEDS:
  for nm,b,k in [('原',9906,'lse'),('扩',n,'lse'),('组合',n,'joint')]:
   pred,_,w=fit(x,g,np.arange(b),v,s,k)
   torch.save(w,W/f'{nm}{s}.pt')
   print(nm,s,metrics(g[v],decode(pred)),flush=True)
