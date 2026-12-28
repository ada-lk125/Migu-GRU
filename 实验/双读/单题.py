"""仅加载双读 GRU 所需的两套编码器和三份权重。"""
import sys
import torch,numpy as np
from pathlib import Path
from 实验.进阶 import 合读 as gru
from 实验.进阶.共用 import LAB,SEEDS,decode,sha,js
from 实验.进阶.表征 import textvec,encoder,enc
@torch.inference_mode()
def answer(q):
 torch.set_num_threads(2)
 lock=js(Path('结果/双读/锁定.json'))
 gru.lookup=lambda path:Path('候选/双读')/path
 names=[f'双读_协同_{s}_联合' for s in SEEDS]
 for f in [Path('GRU/目录.json')]+[gru.lookup(gru.SUB/(k+'.pt')) for k in names]:
  if sha(f)!=lock[str(f)]:raise ValueError(f)
 x=textvec('小鹰+',[q])[:,0]
 tok,net=encoder('千问')
 u=torch.from_numpy(enc(net.half(),tok,[q],'千问',True,32)[:,0]).half().float()
 xx=torch.cat([x,u],1)
 p=np.mean([gru.infer(name,[q],xx)[2] for name in names],0)
 return [LAB[i] for i in np.flatnonzero(decode(p,.4)[0])]
if __name__=='__main__':print('\n'.join(answer(sys.argv[1])))
