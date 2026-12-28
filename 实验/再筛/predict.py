from .fit import *
from 实验.进阶.推理 import finish
from 实验.进阶.核分 import verify
from 实验.进阶.共用 import sets
import subprocess
def paths(h):return [[LAB[j] for j in v] for v in sets(h)]
@torch.inference_mode()
def predict(q,x,xq):
 res={}
 for k,xx in [('扩',x),('千问',xq)]:
  z=[]
  for seed in SEEDS:
   w=torch.load(F/f'{k}{seed}.pt',weights_only=True,map_location='cpu')
   net=make(xx.shape[1],w['kind'],len(w['comb']));net.load_state_dict(w['state']);net.eval()
   pp,_=scores(net((xx-w['center'])/w['scale']),w['comb'])
   z.append(pp.numpy())
  res[k]=np.mean(z,0)
 res['双语义']=.5*(res['扩']+res['千问'])
 gru.lookup=lambda path:F/path
 result=[gru.infer(f'再筛_协同_{s}_小鹰+',q,x) for s in SEEDS]
 for i,k in [(0,'GRU'),(2,'协同GRU')]:res[k]=np.mean([r[i] for r in result],0)
 return res
def main():
 subprocess.run(['shasum','-a','256','-c',str(R/'训练锁.txt')],check=True)
 verify(O/'固定.json');verify(O/'预测锁.json')
 devpred=predict(txt(dev),features()[v],torch.from_numpy(np.load(W/'千问.npy'))[v])
 z={k:metrics(g[v],decode(P)) for k,P in devpred.items()}
 print(z);dump(R/'开发.json',z)
 dump(R/'固定.json',{str(f):sha(f) for f in list(F.rglob('*.pt'))+[R/'计划.md',R/'训练锁.txt',R/'开发.json',Path(__file__).relative_to(Path.cwd()),O/'预测锁.json',Path('GRU/目录.json')]})
 t=read(D/'最终500题.jsonl');base=read(O/'逐题预测.jsonl')
 assert js(O/'基准/输入.json')['题面']==t and txt(base)==txt(t)
 pred=predict(txt(t),*[torch.from_numpy(np.load(F/f)) for f in ('题面.npy','题面千问.npy')])
 bp,score=finish(O/'基准')
 assert bp==js(O/'基准/预测.json')
 goldscore=score['复核联合']
 prev=np.load(O/'新模型分数.npz')['双语义']
 assert paths(decode(.5*(prev+goldscore)))==[r['预测']['新旧合议'] for r in base]
 pred['新旧合议']=.5*(pred['双语义']+goldscore)
 np.savez_compressed(R/'分数.npz',**pred)
 out={k:paths(decode(s)) for k,s in pred.items()}
 jl(R/'逐题预测.jsonl',[dict(**r,预测={k:a[i] for k,a in out.items()}) for i,r in enumerate(t)])
 dump(R/'预测锁.json',{str(f):sha(f) for f in [R/'逐题预测.jsonl',R/'固定.json',R/'分数.npz']})
if __name__=='__main__':main()
