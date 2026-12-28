from .reserve import *
from .review import test
test=[dict(r,source=r["id"],id=q["id"]) for q in R[-700:-200] for r in test if r["input"]==q["input"]];assert len(test)==500
rids={r['id'] for r in read('结果/本轮500/预检作废/相似风险.jsonl')}
other={hashlib.sha256(r['input'].encode()).hexdigest()[:20] for r in R[:-700]+R[-200:]}
rids.update(r['id'] for r in test if other&set(by[r['input']]['his']))
print('replace',len(rids))
fix={0:[25],1:[36],7:[3],9:[25],12:[26],15:[36],17:[36],23:[2,3],26:[26],30:[11],33:[41],35:[30],39:[36],41:[36],53:[35],56:[11],59:[30],64:[10],65:[2],70:[14],71:[36],80:[25],81:[19],102:[36],104:[36],118:[5],113:[2],121:[35],125:[30],107:[30],54:[26],43:[30],100:[35],122:[19],92:[19],36:[35],74:[54],10:[35],72:[21],63:[2,14],96:[64]}
assert len(rids)<=len(fix)
for r,(i,y) in zip([r for r in test if r['id'] in rids],fix.items()):
 z=reserve[i];r.update(input=z['input'],day=z['day'],source='N'+z['id'],template=key(z['input']),target='\n'.join(p[j] for j in y))
dump('最终500题',[dict(id=r['id'],input=r['input']) for r in test])
dump('最终500题参考答案',[{k:v for k,v in r.items() if k!='input'} for r in test])
