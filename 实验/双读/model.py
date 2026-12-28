from .train import *
from 实验.再筛.predict import predict,paths

@torch.inference_mode()
def forward(q,x,xq):
 old=predict(q,x,xq)
 xx=torch.cat([x,xq],1)
 gru.lookup=lambda path:Z/path
 trip=[gru.infer(f'双读_协同_{s}_联合',q,xx) for s in SEEDS]
 direct,count,paired=[np.mean(t,axis=0) for t in zip(*trip)]
 counts=[count]
 cl=[]
 for k in ['lse','joint']:
  zz=[];cc=[]
  for seed in SEEDS:
   w=torch.load(Z/f'{k}{seed}.pt',map_location='cpu',weights_only=True)
   assert w['labels']==LAB
   net=make(xx.shape[1],k,len(w['comb']));net.load_state_dict(w['state']);net.eval()
   p0,c0=scores(net((xx-w['center'])/w['scale']),w['comb'])
   zz.append(p0.numpy());cc.append(c0.numpy())
  cl.append(np.mean(zz,0));counts.append(np.mean(cc,0))
 sem=old['双语义'];orig=old['协同GRU']
 joint=(paired+orig+sem)/3
 pool=(joint*3+cl[0]+cl[1])/5
 def gate(prob,c,weight):
  # 主项不动，副项根据是否需要多项的概率上下浮动。
  ans=prob.copy()
  row=np.arange(len(prob));top=prob.argmax(1)
  ans=np.clip(ans+weight*(c[:,None]-.5),0,1)
  ans[row,top]=prob[row,top]
  return ans
 conf=np.mean(counts,0)
 return {'双语义':sem,'双读GRU':direct,'双读复查':paired,'双读数量':gate(paired,count,.24),
 '联合分类':cl[0],'组合辅助':cl[1],'三路':joint,'三路数量':gate(joint,conf,.24),
 '五路':pool,'五路数量':gate(pool,conf,.24),'五路强数量':gate(pool,conf,.48)}
def choose():
 verify(R/'固定.json');verify(O/'固定.json')
 pr=forward(txt(dev),features()[v],torch.from_numpy(np.load(W/'千问.npy'))[v])
 res={};best=None
 for k,pred in pr.items():
  for t in [.40,.35,.45,.30,.50]:
   s=metrics(truth[b],decode(pred,t))
   val=(s['ok'],-s['miss'],-s['extra'],-abs(t-.4))
   res[f'{k}_{t}']=s
   if best is None or val>best:
    best=val;choice=dict(name=k,cut=t,metrics=s)
 print(choice)
 for k in pr:print(k,[(res[f'{k}_{t}']['ok'],res[f'{k}_{t}']['miss'],res[f'{k}_{t}']['extra']) for t in [.40,.35,.45,.30,.50]])
 dump(L/'开发.json',dict(choice=choice,details=res))
 jl(L/'开发逐题.jsonl',[dict(id=r['id'],input=r['input'],target=r['target'],prediction=ans) for r,ans in zip(dev,paths(decode(pr[choice['name']],choice['cut'])))])
 files=[R/'固定.json',L/'计划.md',L/'开发.json',R/'训练锁.txt',O/'固定.json',O/'预测锁.json',T/'训练集.jsonl',D/'最终500题.jsonl',D/'最终500题参考答案.jsonl',D/'开发集.jsonl',Path('GRU/目录.json'),*Path('实验/双读').glob('*.py'),*Z.rglob('*.pt')]
 dump(L/'锁定.json',{str(f):sha(f) for f in files})
if __name__=='__main__':choose()
