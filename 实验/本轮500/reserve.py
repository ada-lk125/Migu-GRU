from .split import *
from difflib import SequenceMatcher
R=read(D+'最终训练集.jsonl')+read(D+'开发集.jsonl')+read(D+'最终500题.jsonl')+read('数据/回归200题目.jsonl')
ids={r.get('id')[1:] for r in R}
by={r['input']:r for r in a}
B=set().union(*(links(by[r['input']]) for r in R if r['input'] in by))
hs={hashlib.sha256(r['input'].encode()).hexdigest()[:20] for r in R}
raws=read(D+'原始筛选.jsonl')
H=set(json.load(gzip.open('数据/排重.json.gz')))
ts={tpl(r['input']) for r in R}|{tpl(r['input']) for f in glob.glob('数据/*.jsonl') for r in read(f) if 'input' in r}
linked={w for r in raws for w in r['his']}
rng=random.Random(511);rng.shuffle(raws)
ng=collections.defaultdict(set)
def pair(s):return set(zip(s,s[1:]))
for r in R:
 s=norm(r['input'])
 for k in pair(s):ng[k].add(s)
reserve=[]
for r in raws:
 q=r['input'];s=norm(q)
 if not 8<=len(s)<=30 or r['history'] or tpl(q) in ts or fingerprint(q) in H or links(r)&B or hashlib.sha256(q.encode()).hexdigest()[:20] in linked:continue
 if not re.search('冠军|金牌|场地|国籍|身高|得分|几局|助攻|球队|点球|进球|几场|球员|球衣|赛程|比赛|回放|几个|对手|积分|俱乐部|主教练|决赛|小组赛|退役|奥运会|赛季|世界第|排名|球场',q) or re.search('预测|可能|怎么看|会员|[他她你]|胜率|几率|赔率|能不能|会赢|平台|推荐|^好的',q):continue
 if max([SequenceMatcher(None,s,z).ratio() for z,k in collections.Counter(z for t in pair(s) for z in ng[t]).most_common(20)]+[0])>=.86:continue
 B.update(links(r));reserve.append(r)
 if len(reserve)>=350:break
if __name__=='__main__':
 for i,r in enumerate(reserve[:135]):print(i,r['input'],end='|')
