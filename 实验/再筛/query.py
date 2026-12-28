"""在项目根目录运行 .venv/bin/python -m 实验.再筛.query '问题' 双语义"""
from .predict import *
def answer(question,method='双语义'):
 verify(R/'固定.json')
 if method=='新旧合议':
  import tempfile
  from 实验.进阶.执行 import confirm,model,load_plan
  from 实验.进阶.推理 import prepare,stage,required
  plan={'复核联合':load_plan()['设置']['复核联合']}
  confirm(plan)
  with tempfile.TemporaryDirectory() as t:
   dest=Path(t)
   prepare([dict(id='single',input=question)],plan,dest)
   for s in required(plan):stage(model(s),s,dest)
   _,z=finish(dest)
 x=textvec(key,[question])[:,0]
 q=qvec([question]) if method not in ('GRU','协同GRU','扩') else torch.zeros(1,np.load(W/'千问.npy',mmap_mode='r').shape[1])
 pr=predict([question],x,q)
 score=(pr['双语义']+z['复核联合'])/2 if method=='新旧合议' else pr[method]
 return paths(decode(score))[0]
if __name__=='__main__':print('\n'.join(answer(*sys.argv[1:])))
