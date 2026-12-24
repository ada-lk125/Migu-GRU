"""F5 只在顺序和并行输出不同的时候计算题内语义分。"""

import json
from pathlib import Path

import torch
from torch import nn

from GRU.推理 import GRUPredictor
from GRU.预处理 import encode

HOME = Path(__file__).parent


class Rank(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.emb = nn.Embedding(n, 24, padding_idx=0)
        self.gru = nn.GRU(24, 24, batch_first=True)
        self.path = nn.Linear(80, 24, bias=False)
        self.head = nn.Sequential(nn.Linear(72, 40), nn.ReLU(), nn.Linear(40, 1))

    def forward(self, q, a):
        u = self.gru(self.emb(q))[0][:, -1].expand(len(a), -1)
        p = self.path(a)
        return self.head(torch.cat([u, p, u * p], -1)).flatten()


class F5:
    def __init__(self, base=None):
        self.base = base or GRUPredictor()
        self.v = json.loads((HOME / "排序词表.json").read_text())
        self.nets = []
        for seed in (42, 43, 44):
            net = Rank(len(self.v) + 2)
            w = torch.load(
                HOME / f"semantic-{seed}.pt", map_location="cpu", weights_only=True
            )
            # 纯语义分支不需要历史数值特征的标准化参数。
            for k in ("mu", "sd"):
                w.pop(k, None)
            net.load_state_dict(w)
            self.nets.append(net.eval())

    def expand(self, t, base, alt):
        seq = self.base.seq
        q = encode(t, self.base.v)
        h, mem = seq.start([q])
        z, h = seq.step(torch.tensor([seq.bos]), h, mem)
        cs = [tuple(base), tuple(alt)]
        for first in z[0, : seq.eos].topk(3).indices.tolist():
            a = [first]
            state = h
            while True:
                out, state = seq.step(torch.tensor([a[-1]]), state, mem)
                out[0, : a[-1] + 1] = -torch.inf
                j = int(out.argmax())
                if j == seq.eos:
                    break
                a.append(j)
            cs.append(tuple(a))
        cs.extend((i,) for i in self.base.par([q])[0].topk(5).indices.tolist())
        return list(dict.fromkeys(cs))

    @torch.inference_mode()
    def run(self, t):
        raw, alt, base = self.base.one(t, True)
        if raw == alt:
            return base, [base], []
        cs = self.expand(t, base, alt)
        # 路径均值不受集合内排列影响。
        a = torch.zeros(len(cs), 80)
        for j, c in enumerate(cs):
            a[j, list(c)] = 1 / len(c)
        q = encode(t, self.v)[None]
        p = torch.stack([net(q, a) for net in self.nets]).mean(0).softmax(0)
        j = int(p.argmax())
        if (
            j
            and p[j] >= 0.88
            and p[j] - p.topk(2).values[1] >= 0.42
            and p[j] - p[0] >= 0.48
        ):
            return cs[j], cs, p.tolist()
        return base, cs, p.tolist()

    def predict(self, t):
        return [self.base.paths[i] for i in self.run(t)[0]]
