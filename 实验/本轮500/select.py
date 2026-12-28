from .stack import *
from 实验.进阶.共用 import sha,js,jl
from 实验.进阶.核分 import document,verify
def load(f):return torch.load(W/f,weights_only=True,map_location='cpu')
@torch.no_grad()
def branches(q,x,xq):
 pred={};counts={}
 for nm in ('原','扩','组合','千问'):
  z=[];c=[]
  for seed in SEEDS:
   xx=xq if nm=='千问' else x;w=load(f'{nm}{seed}.pt');net=make(xx.shape[1],w['kind'],len(w['comb']));net.load_state_dict(w['state']);net.eval()
   pp,cc=scores(net((xx-w['center'])/w['scale']),w['comb'])
   z.append(pp.numpy());c.append(cc.numpy())
  pred[nm]=np.mean(z,0);counts[nm]=np.mean(c,0)
 pred['近邻']=neighbor(x,features()[:n],torch.tensor(g[:n]).float())
 m=meta();m.load_state_dict(load('融合.pt'))
 h=pack(pred['扩'],pred['组合'],pred['近邻'],counts['扩'],counts['组合'])
 pred['折外融合']=m(torch.from_numpy(h)).squeeze(-1).sigmoid().numpy()
 gru.lookup=lambda path:W/path
 z=[gru.infer(f'扩_协同_{s}_小鹰+',q,x) for s in SEEDS]
 pred['GRU']=np.mean([r[0] for r in z],0)
 pred['协同GRU']=np.mean([r[2] for r in z],0)
 pred['等权']=.5*(pred['协同GRU']+pred['扩'])
 pred['协同融合']=.45*pred['协同GRU']+.35*pred['折外融合']+.2*pred['组合']
 pred['双语义']=.5*pred['千问']+.5*pred['扩']
 pred['跨模型']=.35*pred['千问']+.35*pred['协同GRU']+.3*pred['折外融合']
 from .local import predict
 pred["局部卷积"]=predict(q,x)
 pred["局部协同"]=.4*pred["局部卷积"]+.3*pred["协同GRU"]+.3*pred["扩"]
 pred["四路"]=.3*pred["局部卷积"]+.3*pred["千问"]+.25*pred["协同GRU"]+.15*pred["折外融合"]
 return pred
def choose():
 pred=branches(txt(dev),features()[v],torch.from_numpy(np.load(W/'千问.npy'))[v])
 report={};out={}
 for k,P in pred.items():
  choices=[.4] if k in ('原','扩','组合','近邻','GRU','协同GRU','等权') else [.4,.3,.5,.35,.45]
  tab=[dict(cut=t,**metrics(g[v],decode(P,t))) for t in choices]
  report[k]=max(tab,key=lambda r:(r['ok'],-r['miss']))
  out[k]=decode(P,report[k]['cut'])
  print(k,report[k],flush=True)
 best=max(report,key=lambda k:(report[k]['ok'],-report[k]['miss']))
 dump(O/'开发.json',dict(首选=best,对照=report,附加方案='开发首选分数与复核联合各半，门槛取平均值，预设探索组，不用于选参'))
 np.savez_compressed(O/'开发分数.npz',**pred)
 jl(O/'开发逐题.jsonl',[dict(id=r['id'],input=r['input'],target=r['target'],pred={k:[LAB[j] for j in np.where(z[i])[0]] for k,z in out.items()}) for i,r in enumerate(dev)])
 files=list(W.rglob('*.pt'))+[W/'emb.npy',W/'千问.npy',O/'开发.json',D/'最终训练集.jsonl',D/'开发集.jsonl',D/'最终500题.jsonl',O/'题锁.txt',Path('结果/进阶/版本锁.json'),Path('GRU/目录.json')]+list(Path('实验/本轮500').glob('*.py'))
 dump(O/'固定.json',{str(f):sha(f) for f in files})
def run(q):
 verify(O/'固定.json')
 from .q import qvec
 P=branches(q,textvec(key,q)[:,0],qvec(q))
 cfg=js(O/'开发.json')
 return P,{k:decode(z,cfg['对照'][k]['cut']) for k,z in P.items()}
def final():
 rows=read(D/'最终500题.jsonl')
 assert all(set(r)=={'id','input'} for r in rows)
 P,H=run(txt(rows))
 np.savez_compressed(O/'新模型分数.npz',**P)
 dump(O/'新模型预测.json',{k:[[LAB[j] for j in np.where(i)[0]] for i in v] for k,v in H.items()})
if __name__=='__main__':
 if len(sys.argv)==1:choose()
 elif sys.argv[1]=='正式':final()
 else:
  for k,z in run([sys.argv[1]])[1].items():print(k,[LAB[j] for j in np.where(z[0])[0]])
