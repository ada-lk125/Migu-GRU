from .model import *
def answer(question,method='开发首选'):
 verify(L/'锁定.json')
 cfg=js(L/'开发.json')['choice']
 if method=='合议':
  import tempfile
  from 实验.进阶.执行 import confirm,model,load_plan
  from 实验.进阶.推理 import prepare,stage,required,finish
  plan={'复核联合':load_plan()['设置']['复核联合']}
  confirm(plan)
  with tempfile.TemporaryDirectory() as t:
   dest=Path(t)
   prepare([dict(id='single',input=question)],plan,dest)
   for s in required(plan):stage(model(s),s,dest)
   _,z=finish(dest)
 x=textvec(key,[question])[:,0]
 scores=forward([question],x,qvec([question]))
 if method=='合议':return paths(decode((scores[cfg['name']]+z['复核联合'])/2,(cfg['cut']+.4)/2))[0]
 if method=='开发首选':return paths(decode(scores[cfg['name']],cfg['cut']))[0]
 return paths(decode(scores[method]))[0]
if __name__=='__main__':print('\n'.join(answer(*sys.argv[1:])))
