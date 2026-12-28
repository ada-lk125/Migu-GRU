from 实验.再筛.fit import *
from 实验.进阶.核分 import verify
Z=Path('候选/双读');L=Path('结果/双读')
def combined():
 q=merge(torch.from_numpy(np.load(W/'千问.npy')),torch.from_numpy(np.load(F/'新增语义.npy')))
 return torch.cat([hx(),q],1)
if __name__=='__main__':
 verify(R/'固定.json')
 x=combined();assert x.shape==(m+301,1664)
 if len(sys.argv)>1:
  gru.WORK=Z;gru.splits=lambda f,ver:(full+dev,a,b);gru.allx=lambda k:x[:,None]
  gru.run('双读','协同',int(sys.argv[1]),key='联合')
 else:
  for k in ['lse','joint']:
   for s in SEEDS:
    pred,_,w=fit(x,truth,a,b,s,k)
    torch.save(w,Z/f'{k}{s}.pt')
    print(k,s,metrics(truth[b],decode(pred)),flush=True)
