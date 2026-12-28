from .setup import *
import numpy as np,torch
from 实验.进阶.表征 import encoder,enc
W='候选/再筛/'
cand=[r for r in read(P+'初审.jsonl') if not r['why']]
if __name__=='__main__':
 torch.set_num_threads(2)
 tok,net=encoder('小鹰')
 z=torch.from_numpy(np.load('候选/本轮500/emb.npy')[:len(old)])
 for j in range(0,len(cand),1200):
  x=enc(net,tok,[r['input'] for r in cand[j:j+1200]],'小鹰',True,96)[:,0].astype('float16')
  w,i=(torch.tensor(x).float()@z.T).topk(8)
  np.savez(W+str(j)+'.npz',x=x,w=w.numpy(),i=i.numpy())
  print(j,flush=True)
