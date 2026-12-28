from .select import *
from 实验.进阶.推理 import finish
from 实验.进阶.执行 import load_plan
import subprocess
def freeze():
 verify(O/'固定.json');load_plan()
 rows=read(D/'最终500题.jsonl')
 pred=js(O/'新模型预测.json')
 b=O/'基准'
 assert js(b/'输入.json')['题面']==rows
 bp,z=finish(b);assert bp==js(b/'预测.json')
 pred.update(bp)
 choice=js(O/'开发.json')
 k=choice['首选']
 a=np.load(O/'新模型分数.npz')[k]
 t=choice['对照'][k]['cut']
 h=decode(.5*a+.5*z['复核联合'],(t+.4)*.5)
 pred['新旧合议']=[[LAB[j] for j in np.where(i)[0]] for i in h]
 assert len(rows)==500 and all(len(z)==500 and all(t and set(t)<=set(LAB) for t in z) for z in pred.values())
 f=O/'逐题预测.jsonl'
 assert not f.exists()
 jl(f,[dict(**r,预测={k:v[i] for k,v in pred.items()}) for i,r in enumerate(rows)])
 dump(O/'预测锁.json',{str(x):sha(x) for x in [f,O/'固定.json',O/'新模型分数.npz',b/'预测.json']})
if __name__=='__main__':freeze()
