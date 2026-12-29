"""双向字符 GRU 与两个语义向量共同预测，再按主项复查常见搭配。"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from .公共 import LABELS, SEEDS, checked, encode
from .语义 import vectors


class Reader(nn.Module):
    def __init__(self, chars, width, pairs):
        super().__init__()
        self.char = nn.Embedding(chars, 64, padding_idx=0)
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.text = nn.Sequential(nn.Linear(256, 192), nn.LayerNorm(192), nn.GELU())
        self.knowledge = nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU())
        self.out = nn.Linear(384, len(LABELS))
        self.total = nn.Linear(384, 1)
        self.pair = nn.Linear(384, len(pairs))
        self.noise = nn.Dropout(0.16)

    def forward(self, chars, sent):
        x = pad_sequence(chars, batch_first=True)
        n = torch.tensor(list(map(len, chars)))
        z = self.char(x)
        mask = x.ne(0)
        state, h = self.gru(
            pack_padded_sequence(self.noise(z), n, batch_first=True, enforce_sorted=False)
        )
        hs, _ = pad_packed_sequence(state, batch_first=True)
        pool = hs.masked_fill(~mask[:, :, None], -1.0e4).amax(1)
        a = self.text(torch.cat([h.transpose(0, 1).flatten(1), pool], 1))
        b = self.knowledge(self.noise(sent))
        # 样本级整路失活。不同分支都要有独立作答能力。
        if self.training:
            dropped = torch.rand(len(x), 1)
            a = a * (dropped >= 0.10) / 0.90
            b = b * (dropped < 0.86) / 0.86
        h = self.noise(torch.cat([a, b], 1))
        return self.out(h), self.total(h).view(-1), self.pair(h)


@torch.inference_mode()
def run_model(net, q, x):
    net.eval()
    accum = []
    for a in range(0, len(q), 112):
        accum.append(tuple(z.sigmoid().numpy() for z in net(q[a : a + 112], x[a : a + 112])))
    p, t, m = (np.concatenate(a, 0) for a in zip(*accum))
    return p, t, m


def recheck(p, m, pairs):
    z = p.copy()
    top = p.argmax(1)
    for k, (i, j) in enumerate(pairs):
        ok = top == i
        z[ok, j] = 0.55 * p[ok, j] + 0.45 * m[ok, k]
    return z


def decode(scores):
    if not np.isfinite(scores).all():
        raise ValueError("预测分数无效")
    active = scores >= 0.40
    active[np.arange(len(active)), scores.argmax(1)] = True
    return active


def load(seed):
    file = Path(__file__).parent / "权重" / f"{seed}.pt"
    w = torch.load(checked(file), map_location="cpu", weights_only=True)
    cfg = w["config"]
    if w["paths"] != LABELS or cfg["种子"] != seed or cfg["方法"] != "协同":
        raise ValueError(f"模型配置与目录不符 {file.name}")
    pairs = cfg["搭配"]
    net = Reader(len(w["vocab"]) + 2, len(w["center"]), pairs)
    net.load_state_dict(w["state"])
    return net.eval(), w["vocab"], pairs, w["center"], w["scale"]


class Predictor:
    def __init__(self):
        self.models = [load(seed) for seed in SEEDS]

    def __call__(self, texts):
        if isinstance(texts, str):
            return self([texts])[0]
        if not texts:
            return []
        chars = [encode(t, self.models[0][1]) for t in texts]
        x = vectors(texts)
        votes = []
        for net, vocab, pairs, center, scale in self.models:
            if vocab != self.models[0][1]:
                raise ValueError("三个种子的词表不一致")
            p, _, m = run_model(net, chars, (x - center) / scale)
            votes.append(recheck(p, m, pairs))
        return [[LABELS[j] for j in np.flatnonzero(row)] for row in decode(np.mean(votes, axis=0))]
