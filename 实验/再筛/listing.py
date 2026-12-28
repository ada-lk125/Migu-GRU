from .tag import *
import numpy as np,sys
W='候选/再筛/'
def get():
 for j in range(0,len(pool2),1200):
  try:l=np.load(W+str(j)+'.npz')
  except FileNotFoundError:return
  for i,(w,ids) in enumerate(zip(l['w'],l['i'])):
   labs=[tuple(p.index(k) for k in old[k]['target'].splitlines()) for k in ids]
   yield j+i,labs,round(float(w[0]),3)
if __name__=='__main__':
 L=collections.defaultdict(list)
 for i,r in enumerate(pool2):
  if pre(r):continue
  y=suggest(r['input'])
  if y:L[y].append(i)
 print(sum(map(len,L.values())))
 for y,I in sorted(L.items()):
  print(y,len(I),'|'.join(pool2[i]['input'][:25] for i in random.Random(3).sample(I,min(4,len(I)))))
