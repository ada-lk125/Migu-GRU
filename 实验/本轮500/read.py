import zipfile,re,json,html,hashlib,glob,os,collections
from 提取新日志 import RISK
os.umask(0o077)
h=lambda s:hashlib.sha256(s.encode()).hexdigest()[:20]
with open('数据/本轮500/原始筛选.jsonl','w') as out:
 for f in sorted(glob.glob('../数据/*.xlsx')):
  n=0;c=collections.Counter()
  with zipfile.ZipFile(f).open('xl/worksheets/sheet1.xml') as z:
   rem=b''
   while b:=z.read(1048576):
    *rows,rem=(rem+b).split(b'</row>')
    for r in rows:
     if b'<row r="1">' in r:continue
     n+=1
     def get(col):
      m=re.search(b'<c r="'+col+rb'\d+"[^>]*?(?:/>|>(.*?)</c>)',r,re.S)
      return html.unescape(re.sub(b'<[^>]+>',b'',m[1]).decode()).strip() if m and m[1] else ''
     q=get(b'D');day=get(b'A')[:10];c[day]+=1
     if not q or len(q)>72 or not q.isprintable() or RISK.search(q.replace(' ','')):continue
     w=get(b'W');k=get(b'C')
     his=[]
     if w:
      try:
       for a in json.loads(w):
        if isinstance(a,str):a=json.loads(a)
        if a.get("user"):his.append(h(a["user"].strip()))
        if a.get('role')=='user':his.append(h(a['content'].strip()))
      except:pass
     print(json.dumps(dict(input=q,id=h(get(b'B')),day=day,event=h(k) if k not in ('','null','0','[]','None','-1') else '',his=his,history=bool(w)),ensure_ascii=False),file=out)
  print(f,n,c,flush=True)
