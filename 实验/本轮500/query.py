"""在项目根目录运行 .venv/bin/python -m 实验.本轮500.query '问题' [方案]。"""
from .select import *
def answer(question,method):
 verify(O/'固定.json')
 cfg=js(O/'开发.json')
 if method in ['复核联合','A3','新旧合议']:
  import tempfile
  from 实验.进阶.执行 import confirm,model,load_plan
  from 实验.进阶.推理 import prepare,stage,finish,required
  tag='A3' if method=='A3' else '复核联合'
  plan={tag:load_plan()['设置'][tag]}
  confirm(plan)
  with tempfile.TemporaryDirectory() as t:
   dest=Path(t)
   prepare([dict(id='single',input=question)],plan,dest)
   for s in required(plan):stage(model(s),s,dest)
   ref,z=finish(dest)
  if method!='新旧合议':return ref[tag][0]
 if method in ('新旧合议','开发首选'):name=cfg['首选']
 else:name=method
 if name not in cfg['对照']:raise ValueError('未知方案')
 if name in ['GRU','协同GRU','扩','原','组合','局部卷积','等权','近邻','折外融合','协同融合','局部协同']:
  x=textvec(key,[question])[:,0]
  # 不依赖千问表示的方案不加载千问公开编码器
  score=branches([question],x,torch.zeros(1,load('千问42.pt')['center'].numel()))[name]
 else:score=run([question])[0][name]
 cut=cfg['对照'][name]['cut']
 if method=='新旧合议':
  score=(score+z['复核联合'])/2;cut=(cut+.4)/2
 return [LAB[j] for j in np.where(decode(score,cut)[0])[0]]
if __name__=='__main__':
 print('\n'.join(answer(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '开发首选')))
