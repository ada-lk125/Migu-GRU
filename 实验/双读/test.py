from .model import *
from 实验.进阶.推理 import finish
from 实验.进阶.共用 import diff
def predict_all():
 for f in (L/'锁定.json',R/'固定.json',R/'预测锁.json',O/'固定.json',O/'预测锁.json'):verify(f)
 t=read(D/'最终500题.jsonl')
 assert len(t)==500 and t==js(O/'基准/输入.json')['题面']
 h=forward(txt(t),*[torch.from_numpy(np.load(F/f)) for f in ('题面.npy','题面千问.npy')])
 assert np.allclose(h['双语义'],np.load(R/'分数.npz')['双语义'],atol=1e-5)
 bp,z=finish(O/'基准');assert bp==js(O/'基准/预测.json')
 choice=js(L/'开发.json')['choice']
 v=h[choice['name']];cut=choice['cut']
 pred={k:paths(decode(s)) for k,s in h.items()}
 pred['开发首选']=paths(decode(v,cut))
 pred['合议']=paths(decode(.5*(v+z['复核联合']),.5*(cut+.40)))
 np.savez_compressed(L/'各路径分数.npz',**h,合议=.5*(v+z['复核联合']))
 jl(L/'逐题预测.jsonl',[dict(**r,预测={k:vals[i] for k,vals in pred.items()}) for i,r in enumerate(t)])
 dump(L/'预测锁.json',{str(f):sha(f) for f in [L/'逐题预测.jsonl',L/'各路径分数.npz',L/'锁定.json']})
def score():
 verify(L/'预测锁.json');verify(L/'锁定.json')
 current=read(L/'逐题预测.jsonl');prev=read(R/'逐题预测.jsonl');earlier=read(O/'逐题预测.jsonl')
 ref=read(D/'最终500题参考答案.jsonl');gold=y(ref)
 assert all([r['id'] for r in rs]==[r['id'] for r in ref] for rs in [current,prev,earlier])
 assert txt(current)==txt(prev)==txt(earlier)
 values={'上轮GRU':[r['预测']['GRU'] for r in prev],'上轮协同':[r['预测']['协同GRU'] for r in prev],'原最佳合议':[r['预测']['新旧合议'] for r in earlier]}
 values.update({k:[r['预测'][k] for r in current] for k in current[0]['预测']})
 def vec(k):return y([dict(target='\n'.join(v)) for v in values[k]])
 stats={}
 for k in values:
  H=vec(k);s=metrics(gold,H)
  for tag in ['上轮GRU','原最佳合议','双读复查','五路']:
   s[tag]=diff(gold,H,vec(tag),current)
  stats[k]=s;print(k,s['ok'],s['singleok'],s['multiok'],s['miss'],s['extra'],[len(t) for t in s['原最佳合议'].values()])
 dump(L/'成绩.json',stats)
 jl(L/'逐题结果.jsonl',[dict(**r,target=ref[i]['target'],outputs={k:vs[i] for k,vs in values.items()}) for i,r in enumerate(read(D/'最终500题.jsonl'))])
if __name__=='__main__':
 if not (L/'预测锁.json').exists():predict_all()
 score()
