from .train import *
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
verify(L/'预测锁.json');verify(L/'锁定.json')
rr=read(L/'逐题结果.jsonl');stats=js(L/'成绩.json');wb=Workbook();wb.remove(wb.active)
assert len(rr)==len(set(r['id'] for r in rr))==500
def table(name,heads,rows,widths):
 sh=wb.create_sheet(name);sh.freeze_panes='D2' if name=='500题' else 'B2'
 sh.sheet_view.showGridLines=False
 for i,w in enumerate(widths,1):sh.column_dimensions[get_column_letter(i)].width=w
 for i,row in enumerate([heads]+rows,1):
  sh.append(row)
  sh.row_dimensions[i].height=39 if i==1 else max(40,max(str(x).count('\n')+1 for x in row)*32)
  for c in sh[i]:
   if isinstance(c.value,str):c.data_type='s'
   if isinstance(c.value,float):c.number_format='0.0%'
   c.font=Font(name='PingFang SC',bold=i==1,color='FFFFFF' if i==1 else '173144')
   c.alignment=Alignment(wrap_text=True,vertical='center')
   color='13445C' if i==1 else {'改对':'CEF4E6','改错':'FFDCD1'}.get(c.value,'F1F7FA' if i%2==0 else 'FFFFFF')
   c.fill=PatternFill('solid',fgColor=color)
 sh.auto_filter.ref=sh.dimensions
keys=list(stats)
summary=[]
for k,s in stats.items():
 d=s['上轮GRU']
 summary.append([k,s['ok'],s['ok']/500,s['singleok'],s['multiok'],s['miss'],s['extra'],len(d['改对']),len(d['改错'])])
table('结果',['方案','全对 /500','准确率','单项对 /456','多项对 /44','多项漏 /44','单项多选 /456','比上轮GRU改对','比上轮GRU改错'],summary,[22]+[17]*8)
detail=[]
for r in rr:
 t=set(r['target'].splitlines());a=r['outputs'];z={(1,1):'都对',(0,0):'都错',(0,1):'改对',(1,0):'改错'}[set(a['上轮GRU'])==t,set(a['双读复查'])==t]
 detail.append([r['id'],r['input'],r['target'],z]+['\n'.join(a[k]) for k in keys])
table('500题',['题号','原话','正确路径','双读复查较上轮GRU']+keys,detail,[11,46,46,19]+[45]*len(keys))
f=L/'500题结果.xlsx';wb.save(f)
q=list(load_workbook(f,read_only=True)['500题'].values)[1:]
for j,k in enumerate(keys):
 assert sum(set(r[2].splitlines())==set(r[j+4].splitlines()) for r in q)==stats[k]['ok']
print(len(q),len(keys),f)
