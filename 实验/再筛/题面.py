from .fit import *
t=txt(read(D/'最终500题.jsonl'))
np.save(F/'题面.npy',textvec(key,t)[:,0].numpy())
np.save(F/'题面千问.npy',qvec(t).numpy())
