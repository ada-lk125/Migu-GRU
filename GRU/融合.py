"""逐路径共享一个校准器。训练特征来自折外预测，部署只接收问题和基础模型输出。"""

import numpy as np
import torch
from torch import nn
from .路径 import merge


def decode(p, threshold=0.4):
    return [np.flatnonzero(x >= threshold).tolist() or [int(x.argmax())] for x in p]


def sequence(z, offsets):
    # 每个前缀只比较合法位置，记录每项在可选时的最高分，包括没被贪心选中的项。
    z = z.copy()
    ends = offsets[1:] - 1
    starts = offsets[:-1]
    z[starts, -1] = -np.inf
    picked = z.argmax(1)
    for i in range(1, max(1, int(np.diff(offsets).max()))):
        j = starts[starts + i <= ends] + i
        z[j] = np.where(np.arange(z.shape[1]) <= picked[j - 1, None], -np.inf, z[j])
        picked[j] = z[j].argmax(1)
    assert (picked[ends] == 80).all() and np.sum(picked == 80) == len(ends)
    soft = np.exp(z - z.max(1, keepdims=True))
    soft /= soft.sum(1, keepdims=True)
    seq = np.zeros((len(ends), 81), bool)
    seq[np.repeat(np.arange(len(seq)), np.diff(offsets)), picked] = True
    return seq[:, :80], np.maximum.reduceat(soft[:, :80], starts, axis=0), soft[starts, :80]


def mask(ids):
    result = np.zeros((len(ids), 80), bool)
    for j, q in enumerate(ids):
        result[j, q] = True
    return result


def indices(m):
    return [np.flatnonzero(x).tolist() for x in m]


def features(text, seq, p, first, b):
    par = mask(decode(b))
    rule = mask([merge(t, s, a) for t, s, a in zip(text, indices(seq), indices(par))])
    log = lambda x: np.log(np.clip(x, 1e-6, 1) / np.clip(1 - x, 1e-6, 1)).clip(-10, 10) / 5
    base = [
        seq,
        par,
        rule,
        p,
        b,
        first,
        log(p),
        log(b),
        p * b,
        seq * b,
        rule * b,
        par * p,
        b == b.max(1, keepdims=True),
    ]
    # 高于任一路前五候选的分数，或本来就能被补选的项，均可参与竞争。
    valid = seq | par | rule
    for x in (p, b):
        v = np.partition(x, -5, axis=1)
        valid |= (x >= v[:, -5:][:, :1]) & (x > 0)
        base.extend([np.broadcast_to(v[:, j, None], p.shape) for j in (-1, -2)])
    for x in (seq, par, rule):
        base.append(np.broadcast_to(x.sum(1, keepdims=True) > 1, p.shape))
    return np.stack(base, axis=2).astype("float32"), valid


def fit(x, y):
    x, y = torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
    model = nn.Linear(x.shape[1], 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt = torch.optim.LBFGS(model.parameters(), max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (
            nn.functional.binary_cross_entropy_with_logits(model(x).ravel(), y, reduction="sum")
            + model.weight.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    return model.weight.detach().numpy()[0], float(model.bias.detach().item())


def predict(x, valid, w, bias):
    logits = np.where(valid, x @ w + bias, -50)
    p = 1 / (1 + np.exp(-logits))
    seq, par, rule = [x[:, :, i].astype(bool) for i in range(3)]
    union = par | seq
    common = par & seq
    choices = np.stack([rule, seq, par, union, common], 1)
    # 同题不同答案比较独立 Bernoulli 对数似然，共同的负例项可消去。
    score = (logits[:, None, :] * choices).sum(2)
    score[~choices.any(2)] = -np.inf
    best = choices[np.arange(len(x)), score.argmax(1)]
    return p, dict(
        顺序=seq,
        路径=par,
        原合并=rule,
        两路并集=union,
        候选重排=best,
        逐项融合=mask(decode(p, 0.5)),
        融合偏召回=mask(decode(p, 0.35)),
    )
