from 实验.进阶.执行 import *
dest=ROOT/'结果/本轮500/基准'
plan=load_plan()
cfg={k:plan['设置'][k] for k in ['A3','复核联合']}
confirm(cfg)
rows=read(DATA/'本轮500/最终500题.jsonl')
if not (dest/'输入.json').exists():prepare(rows,cfg,dest)
assert js(dest/'输入.json')['题面']==rows
for tag in required(cfg):stage(model(tag),tag,dest)
pred,s=finish(dest)
dump(dest/'预测.json',pred)
