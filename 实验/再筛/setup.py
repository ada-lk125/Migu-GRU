from 实验.本轮500.split import *
from difflib import SequenceMatcher
P='数据/再筛/'
save=lambda name,rows:dump('../再筛/'+name,rows)
old=read(D+'最终训练集.jsonl')
dev=read(D+'开发集.jsonl')
test=read(D+'最终500题.jsonl')
raw=read(D+'原始筛选.jsonl')
by=collections.defaultdict(list)
for r in raw:by[r['input']].append(r)
def combined(q):
 return set().union(*(links(r) for r in by.get(q,[dict(input=q,his=[],event='')])))
def clean(q):
 s=re.sub('足球|篮球|球队|队|的|查看|查询|最新|现在|帮我|我想看|请问|播放|好的|我想知道|全部|所有|我想|我要看|比赛','',norm(q))
 s=re.sub('英超|德甲|法甲|西甲|意甲|中超|欧冠|wcba|cba|nba|wnba|亚冠|英冠|中甲|西乙|德乙|法乙|ufc|wtt|wcba','联',s)
 s=re.sub('今晚|昨天|明天|昨晚|今年|今天|今日|明日|昨日|本周|本赛季|目前|近期|昨夜','',s)
 return re.sub('[0-9一二三四五六七八九十]+','0',rx.sub('@',s))
def main():
 held=dev+test+read('数据/回归200题目.jsonl')
 blocks=set().union(*(combined(r['input']) for r in held))
 blocked={tpl(r['input']) for r in held};exact={fingerprint(r['input']) for r in old+held}
 templates={clean(r['input']) for r in held}
 known=set(json.load(gzip.open('数据/排重.json.gz')))
 origin={r['input'] for r in a};seen=set();out=[]
 for q,rs in by.items():
  r=rs[0];s=norm(q);u=clean(q)
  reason=''
  if len(s)<3:reason='短句'
  elif fingerprint(q) in exact or fingerprint(q) in known:reason='历史题面命中'
  elif s in seen:reason='规范重复'
  elif combined(q)&blocks or tpl(q) in blocked or u in templates:reason='同组保护'
  else:seen.add(s)
  out.append(dict(input=q,id='R'+r['id'],day=r['day'],source='候选' if q in origin else '漏筛',why=reason))
 save('初审',out)
 print(collections.Counter(r['why'] for r in out))
 print(collections.Counter(r['input'][-4:] for r in out if not r['why'] and len(r['input'])>=6).most_common(45))
if __name__=='__main__':main()
