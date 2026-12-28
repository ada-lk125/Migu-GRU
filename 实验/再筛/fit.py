from 实验.本轮500.train import *
from 实验.本轮500.q import qvec
from 实验.进阶.共用 import sha,js,jl
R=Path('结果/再筛');F=Path('候选/再筛');T=Path('数据/再筛')
more=read(T/'新增.jsonl');full=read(T/'训练集.jsonl')
assert full==train+more and len(train)==10093 and len(dev)==301
m=len(full);a=np.arange(m);b=np.arange(m,m+len(dev));truth=y(full+dev)
def merge(x,x1):return torch.cat((x[:n],x1.float(),x[n:]))
def hx():
 audit=read(T/'入选复核.jsonl')
 assert [r['input'] for r in audit]==txt(more)
 mat=np.concatenate([np.load(f)['x'] for f in sorted(F.glob('[0-9]*.npz'),key=lambda f:int(f.stem))])
 return merge(features(),torch.from_numpy(mat[[r['index'] for r in audit]]))
def run():
 if len(sys.argv)>1:
  gru.WORK=F;X=hx();gru.splits=lambda f,ver:(full+dev,a,b);gru.allx=lambda k:X[:,None]
  gru.run('再筛','协同',int(sys.argv[1]));return
 q=F/'新增语义.npy'
 if not q.exists():np.save(q,qvec(txt(more)).numpy())
 for tag,x in [('扩',hx()),('千问',merge(torch.from_numpy(np.load(W/'千问.npy')),torch.from_numpy(np.load(q))))]:
  for s in SEEDS:
   pred,_,w=fit(x,truth,a,b,s,'lse')
   torch.save(w,F/f'{tag}{s}.pt')
   print(tag,s,metrics(truth[b],decode(pred)),flush=True)
if __name__=='__main__':run()
