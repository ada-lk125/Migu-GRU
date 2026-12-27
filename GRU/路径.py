"""双向编码、各路径独立字权重及共享的补选逻辑。"""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from .模型 import SetGRU
from .预处理 import clean
from .补选 import combinations, gru_clear, narrow


class Attention(SetGRU):
    """每条路径都给原文各字分配权重，所得分数加到末状态分数上。"""

    def __init__(self, n, mode):
        super().__init__(n, 80, bi=True)
        assert mode == "B"
        self.query = nn.Linear(128, 80, bias=False)
        self.extra = nn.Parameter(torch.zeros(80, 128))

    def forward(self, questions):
        x = pad_sequence(questions, batch_first=True)
        packed = pack_padded_sequence(
            self.embedding(x), [len(q) for q in questions], batch_first=True, enforce_sorted=False
        )
        seq, h = self.encoder(packed)
        states, _ = pad_packed_sequence(seq, batch_first=True)  # N,T,128
        final = self.head(h.transpose(0, 1).flatten(1))
        z = self.query(states)
        scores = z.transpose(1, 2).masked_fill(x[:, None, :].eq(0), -torch.inf)
        context = scores.softmax(-1) @ states  # N,80,128
        return final + (context * self.extra).sum(-1)


def merge(t, s, a):
    c = gru_clear(clean(t))
    return a if c and set(a) == c else narrow(s, a, combinations(t), trust_parallel=True)
