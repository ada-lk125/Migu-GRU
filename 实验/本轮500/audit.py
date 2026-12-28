from .pool import *
from difflib import SequenceMatcher
test=read(D+'最终500题.jsonl')
train=read(D+'最终训练集.jsonl')
dev=read(D+'开发集.jsonl')
past=read('数据/回归200题目.jsonl')
ref=train+dev+past
refset={fingerprint(r['input']) for r in ref}
H=set(json.load(gzip.open('数据/排重.json.gz')))
assert not ({fingerprint(r['input']) for r in test}&(refset|H))
ng=collections.defaultdict(set)
def pairs(s):return set(zip(s,s[1:]))
t={tpl(r['input']) for r in ref}
for i,r in enumerate(ref):
 for z in pairs(norm(r['input'])):ng[z].add(i)
risk=[]
for r in test:
 q=r['input'];s=norm(q)
 a=collections.Counter(i for z in pairs(s) for i in ng[z])
 b=max([(SequenceMatcher(None,s,norm(ref[i]['input'])).ratio(),i) for i,k in a.most_common(20)]+[(0,0)])
 if b[0]>=.86 or tpl(q) in t:
  risk.append(dict(id=r['id'],近似度=round(b[0],3),对照=ref[b[1]]['id']))
dump('相似风险',risk)
print('risk',len(risk),'tmpl',sum(tpl(r['input']) in t for r in test))
R=read(D+'原始筛选.jsonl'); raw={r['id']:r for r in R}
def hs(rows):
 return {z for r in rows for z in r['his']+[hashlib.sha256(r['input'].encode()).hexdigest()[:20]]}
new=hs([raw[r['id'][1:]] for r in train[9906:]+dev[:200]])
print('olddev',len(hs([dict(input=r['input'],his=[]) for r in train[:9906]+dev[200:]+past])&new))
print('history',sum(bool(r['his']) for r in R))
