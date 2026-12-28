from .listing import *
ref=dev+test+read('数据/回归200题目.jsonl')
# Group variations in sports names, repeated entity substitutions, scores and date prefixes
def sk(q):
 s=clean(q)
 for pat in ('效力过哪支','效力过哪些','效力最久','参加过哪几届','拿过哪些奥运金牌','在哪届奥运会首次夺牌','哪个队','参加过奥运会吗','赛前看点','比赛前瞻','伤停停赛','技术特点','打过哪些位置','踢什么位置','晋级规则','谁赢了','射手榜','积分排名','实时比分','数据统计','关键数据','转会费','多久结束','赛后复盘','赛后采访','首发名单','上一场比分','最近比赛结果'):
  if s.endswith(pat):return pat
 return s
blocked={sk(r['input']) for r in ref}
def near(q):
 if sk(q) in blocked:return True
 s=norm(q)
 for t in texts:
  if abs(len(t)-len(s))>0.16*max(len(t),len(s)):continue
  if len(set(t)&set(s))<min(len(set(t)),len(set(s)))*.65:continue
  if SequenceMatcher(None,t,s).ratio()>=.84:return True
 return False
texts=[norm(r['input']) for r in ref]
def report():
 rows=[]
 for i,r in enumerate(pool2):
  q=r['input'];why=pre(r)
  if not why and near(q):why='近似'
  rows.append(dict(r,y=suggest(q) if not why else (),why=why))
 save('复筛',rows)
 print(collections.Counter(tuple(r['y']) for r in rows))
if __name__=='__main__':report()
