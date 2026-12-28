from .predict import *
from 实验.进阶.共用 import diff
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Alignment,PatternFill,Font
from openpyxl.utils import get_column_letter
from collections import Counter
verify(R/'预测锁.json');verify(R/'固定.json');verify(O/'预测锁.json')
old=read(O/'逐题预测.jsonl');new=read(R/'逐题预测.jsonl')
ans=read(D/'最终500题参考答案.jsonl')
assert len(ans)==len(new)==500 and all(x['id']==z['id']==a['id'] and x['input']==z['input'] for x,z,a in zip(old,new,ans))
G=y(ans)
keys=['新旧合议','双语义','协同GRU','GRU','扩','千问']
stats={};out={};summary=[];detail=[]
for k in keys:
 for nm,Q in [('上次',old),('再筛',new)]:
  H=y([dict(target='\n'.join(r['预测'][k])) for r in Q]);out[nm+k]=H
  s=metrics(G,H);s.update(diff(G,H,out['上次'+k],new));stats[nm+k]=s
  summary.append([nm+{'扩':'Harrier 分类','千问':'千问向量分类'}.get(k,k),10093 if nm=='上次' else m,s['ok'],s['ok']/500,s['singleok'],s['multiok'],s['miss'],s['extra'],len(s['改对']) if nm=='再筛' else '—',len(s['改错']) if nm=='再筛' else '—'])
  print(nm+k,s['ok'],s['miss'],s['extra'],len(s['改对']),len(s['改错']))
assert stats['上次新旧合议']['ok']==462
dump(R/'成绩.json',stats)
def show(v):return '\n'.join(LAB[i] for i in np.flatnonzero(v))
for i,r in enumerate(new):
 result=[r['id'],r['input'],show(G[i])]
 for k in keys:
  a,c=[out[t+k][i] for t in ['上次','再筛']]
  result.extend([show(a),show(c),{(True,True):'都对',(True,False):'改错',(False,True):'改对',(False,False):'都错'}[(np.array_equal(G[i],a),np.array_equal(G[i],c))]])
 detail.append(result)
book=Workbook();book.remove(book.active)
def add(title,head,data,widths,pin='B2'):
 ws=book.create_sheet(title);ws.freeze_panes=pin;ws.sheet_view.showGridLines=False
 for j,w in enumerate(widths,1):ws.column_dimensions[get_column_letter(j)].width=w
 for i,row in enumerate([head]+data,1):
  ws.append(row);ws.row_dimensions[i].height=38 if i==1 else max(35,max(1+str(v).count('\n') for v in row)*29)
  for cell in ws[i]:
   if isinstance(cell.value,str):cell.data_type='s'
   bg='18405C' if i==1 else {'改错':'FFE2DE','改对':'C6F2DC'}.get(cell.value,'F0F6FA' if i%2==0 else 'FFFFFF')
   cell.fill=PatternFill('solid',fgColor=bg);cell.font=Font(name='PingFang SC',size=11,color='FFFFFF' if i==1 else '152E43',bold=i==1)
   cell.alignment=Alignment(vertical='center',wrap_text=True)
   if isinstance(cell.value,float):cell.number_format='0.0%'
 ws.auto_filter.ref=ws.dimensions
add('同卷比较',['方法','训练条数¹','全对 / 500','准确率','单项对 / 456','多项对 / 44','多项漏 / 44','单项多选 / 456','较上次改对','较上次改错'],summary,[28]+[16]*9)
ws=book.worksheets[0];ws.merge_cells('A15:J15');ws['A15']='¹ 合议只更新双语义分支，复核联合固定。500 道题已使用过，仅作回归。各方法和各自上次比。'
add('逐题500',['题号','用户原话','参考完整路径']+[k+' · '+n for k in keys for n in ['上次','再筛','变化']],detail,[11,47,45]+[45,45,17]*len(keys),'D2')
add('路径分布',['目录路径','上次','本次新增','合计'],[[l,int(y0),int(y1),int(y0+y1)] for l,y0,y1 in zip(LAB,g[:n].sum(0),truth[n:m].sum(0))],[70,14,14,14])
direc=read(T/'去向.jsonl');days=sorted(set(r['day'] for r in direc))
add('每日去向',['首次出现日','去重原话数','本次新增','其中原候选','其中初筛遗漏'],[[d,len(L),sum(r['reason']=='新增' for r in L)]+[sum(r['reason']=='新增' and r['prior']==a for r in L) for a in ['候选','漏筛']] for d in days for L in [[r for r in direc if r['day']==d]]],[21]*5)
audit=read(T/'入选复核.jsonl')
add('新增样本',['编号','日期','原话','完整路径','来源','复核方式'],[[r['id'],r['day'],r['input'],r['target'],r['prior'],r['review']] for r in audit],[28,18,56,52,15,18])
f=R/'500题对照.xlsx';book.save(f)
wb=load_workbook(f,read_only=True);print([(s.title,s.max_row) for s in wb])
rr=list(wb['逐题500'].values)[1:]
for j,k in enumerate(keys):
 for t,tag in enumerate(['上次','再筛']):assert sum(r[2]==r[3+j*3+t] for r in rr)==stats[tag+k]['ok']
assert sum(r[2] for r in list(wb['每日去向'].values)[1:])==len(more)
for row in rr:
 if row[5] in ['改对','改错']:print(*row[:6])
