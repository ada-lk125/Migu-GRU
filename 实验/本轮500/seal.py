from .review import *
import os
os.umask(0o077)
bad=set(map(int,'''7 13 17 23 27 29 30 40 42 53 55 58 59 69 71 72 74 79 84 86 89 100 103 105 107 108 109 110 121 135 144 148 151 153 159 163 167 169 172 173 180 182 184 188 195 196 198 199 200 205 208 210 211 214 217 220 223 227 252 259 262 266 268 270 272 277 279 283 284 293 295 297 309 311 318 326 331 332 334 336 337 338 339 342 345 346 355 357 360 365 366 367 375 377 382 386 387 390 394 397 401 404 405 410 411 418 420 422 435 438 441 450 453 455 457 461 464 471 475 477 480 486 487 489 491 499 502 503 504 505 509 510 514 525 529 535 544 547 550 552 554 556 558 562 567 569'''.split()))
ed={64:[29],166:[3],225:[2,3],234:[5,30],260:[48],348:[2,30],381:[10,12],478:[5,30],498:[41,62],501:[2,8],520:[39],531:[36],568:[2,30]}
valid=[]
for j,(i,r) in enumerate(res):
 if j in bad:continue
 if j in ed:r=pack(i,ed[j])
 valid.append((i,r))
def unique(i,r):
 q=r['input']
 if re.search('踢什么位置|踢哪个位置',q):return '位置'
 if re.search('斯诺克.*回放|斯诺克.*回看',q):return '斯诺克'
 return r['template']
groups=collections.defaultdict(list)
for i,r in valid:groups[unique(i,r)].append((i,r))
rng=random.Random(158)
keys=sorted(groups);rng.shuffle(keys)
dev=[];train=[];dt=set();tt=set()
for k in keys:
 b=groups[k];lt=set().union(*(links(a[i]) for i,r in b))
 if lt&used:continue
 if len(dev)<200 and not lt&tt:
  dev.append(b[0][1]);dt.update(lt)
 elif not lt&dt:
  train.extend(r for i,r in b[:3]);tt.update(lt)
assert not (dt&tt or used&dt or used&tt)
dev+=read('数据/开发集.jsonl')
allrows=old+train
assert len({fingerprint(r['input']) for r in train+test+dev})==len(train+test+dev)
assert not {fingerprint(r['input']) for r in test+dev[:200]+train}&{fingerprint(r['input']) for r in old}
dump('最终训练集',allrows);dump('开发集',dev)
rng.shuffle(test)
for i,r in enumerate(test):
 r['source']=r['id'];r['id']='T%03d'%(i+1)
dump('最终500题',[dict(id=r['id'],input=r['input']) for r in test])
dump('最终500题参考答案',[{k:v for k,v in r.items() if k!='input'} for r in test])
for rows in [train,dev,test]:print(len(rows),collections.Counter(tuple(p.index(t) for t in r['target'].splitlines()) for r in rows).most_common(15))
