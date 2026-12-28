from .select import *
from collections import Counter
import subprocess
from openpyxl import Workbook,load_workbook
from openpyxl.styles import PatternFill,Font,Alignment
from openpyxl.utils import get_column_letter
verify(O/'固定.json');verify(O/'预测锁.json')
subprocess.run(['shasum','-a','256','-c',str(O/'题锁.txt')],check=True)
qs=read(O/'逐题预测.jsonl')
answers=read(D/'最终500题参考答案.jsonl')
assert len(qs)==len(answers)==500 and all(q['id']==a['id'] for q,a in zip(qs,answers))
G=y(answers);names=list(qs[0]['预测'])
def tags(row):return [LAB.index(x) for x in row['target'].splitlines()]
def category(a):
 ids=tags(a)
 return {(5,30):'动作找视频',(2,3):'先定位再查赛果',(10,11):'积分与排名',(30,):'赛事视频（含直播）',(29,):'个人影像'}.get(tuple(ids),'其他多项' if len(ids)>1 else LAB[ids[0]].split('—')[-1])
cats=[category(a) for a in answers]
probs={k:np.array([[x in r['预测'][k] for x in LAB] for r in qs]) for k in names}
right={k:(v==G).all(1) for k,v in probs.items()}
def diff(k,l):
 return [[q['id'] for q,h in zip(qs,m) if h] for m in [right[l]&~right[k],right[k]&~right[l]]]
S={k:metrics(G,P) for k,P in probs.items()}
for k in names:
 S[k]['全体有漏']=int((G&~probs[k]).any(1).sum());S[k]['全体多选']=int((~G&probs[k]).any(1).sum())
 S[k]['比复核联合改对改错']=diff('复核联合',k)
order=sorted(names,key=lambda k:-S[k]['ok']);best=order[0];devbest=js(O/'开发.json')['首选']
dump(O/'成绩.json',S)
jl(O/'逐题结果.jsonl',[dict(**r,答案=a['target'],分类=c,全对={k:bool(right[k][i]) for k in names}) for i,(r,a,c) in enumerate(zip(qs,answers,cats))])
book=Workbook();book.remove(book.active)
def sheet(title,header,rows,widths,freeze='B2'):
 sh=book.create_sheet(title);sh.freeze_panes=freeze;sh.sheet_view.showGridLines=False
 for j,w in enumerate(widths,1):sh.column_dimensions[get_column_letter(j)].width=w
 for i,row in enumerate([header]+rows,1):
  sh.append(row);sh.row_dimensions[i].height=34 if i==1 else max(32,17*max(sum(1+len(t)*2//max(6,w-3) for t in str(a).split('\n')) for a,w in zip(row,widths)))
  for cell in sh[i]:
   if cell.data_type=='f':cell.data_type='s'
   color='123849' if i==1 else 'D7F2E5' if cell.value=='对' else 'FBE0D7' if cell.value=='错' else 'EDF5F7' if i%2==0 else 'FFFFFF'
   cell.font=Font(name='PingFang SC',size=10,bold=i==1,color='FFFFFF' if i==1 else '163342')
   cell.fill=PatternFill('solid',fgColor=color)
   cell.alignment=Alignment(vertical='center',wrap_text=True)
 sh.auto_filter.ref=sh.dimensions
 return sh
summary=[]
for k in order:
 r=S[k];up,dn=r['比复核联合改对改错']
 summary.append([k,r['ok'],r['ok']/500,r['singleok'],r['multiok'],r['miss'],r['extra'],r['全体有漏'],r['全体多选'],len(up),len(dn)])
m=int((G.sum(1)>1).sum())
sh=sheet('全对成绩',['模型','答对 / 500','准确率',f'单项对 / {500-m}',f'多项对 / {m}',f'多项漏 / {m}',f'单项多 / {500-m}','有漏题数','有多选题数','比复核联合改对','比复核联合改错'],summary,[19]+[15]*10)
for cell in list(sh.columns)[2][1:]:cell.number_format='0.0%'
sheet('逐题对照',['题号','用户原话','正确完整路径','类型','日志日期']+sum(([k,k+' 判定'] for k in order),[]),[[q['id'],q['input'],a['target'],c,a['day']]+sum((['\n'.join(q['预测'][k]),'对' if right[k][i] else '错'] for k in order),[]) for i,(q,a,c) in enumerate(zip(qs,answers,cats))],[11,44,45,21,16]+[45,13]*len(order),'D2')
sheet('题型全对数',['题型','题量']+order,[[c,n]+[int(right[k][np.array(cats)==c].sum()) for k in order] for c,n in Counter(cats).most_common()],[26,11]+[16]*len(order))
sheet('每条路径',['完整路径','训练','考题']+sum(([k+' 漏',k+' 多'] for k in order),[]),[[v,int(ytrain[i]),int(G[:,i].sum())]+sum(([int((G[:,i]&~probs[k][:,i]).sum()),int((~G[:,i]&probs[k][:,i]).sum())] for k in order),[]) for i,(v,ytrain) in enumerate(zip(LAB,[y(train).sum(0)]*len(LAB)))],[50,10,10]+[15,15]*len(order))
sheet('错题分析',['题号','原话','正确','最高分方法漏选','最高分方法多选','复核联合','最高分方法'],[[q['id'],q['input'],a['target'],'\n'.join(sorted(set(a['target'].splitlines())-set(q['预测'][best]))),'\n'.join(sorted(set(q['预测'][best])-set(a['target'].splitlines()))),'\n'.join(q['预测']['复核联合']),'\n'.join(q['预测'][best])] for i,(q,a) in enumerate(zip(qs,answers)) if not right[best][i] or not right['复核联合'][i]],[10,42,45,40,40,44,44])
file=O/'最终测试结果.xlsx';book.save(file)
wb=load_workbook(file,read_only=True);rr=list(wb['逐题对照'].values)[1:]
assert len(rr)==500
for j,k in enumerate(order):
 assert sum(set(x[2].splitlines())==set(x[5+2*j].splitlines()) for x in rr)==S[k]['ok']
print('dev',devbest,'paths',int((G.sum(0)>0).sum()),'multi',m,Counter(cats));print(summary)
for l,k in [('原','扩'),('复核联合',best),('复核联合',devbest)]:
 up,dn=diff(l,k);print(l,k,len(up),len(dn))
 for ids in [up[:3],dn[:3]]:
  for i,q in enumerate(qs):
   if q['id'] in ids:print(q['id'],q['input'],tags(answers[i]),[[LAB.index(z) for z in q['预测'][nm]] for nm in [l,k]])
