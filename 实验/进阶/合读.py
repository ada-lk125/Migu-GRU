"""双向字符 GRU 结合固定语义向量。先独立学主问题，再由同一道题的完整答案监督需要的搭配。"""

import sys, hashlib, time
from pathlib import Path
from collections import Counter
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
from GRU.预处理 import clean, encode
from .向量学习 import splits, multiloss, probe
from .共用 import LAB, SEEDS, dump, lookup, txt, decode, WORK, OUT, y
from .表征 import allx

SUB = Path("合读")


class Reader(nn.Module):
    def __init__(self, chars, width, pairs, mode):
        super().__init__()
        self.mode = mode
        self.char = nn.Embedding(chars, 64, padding_idx=0)
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.text = nn.Sequential(nn.Linear(256, 192), nn.LayerNorm(192), nn.GELU())
        self.knowledge = nn.Sequential(nn.Linear(width, 192), nn.LayerNorm(192), nn.GELU())
        self.out = nn.Linear(384, len(LAB))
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
            if self.mode != "字":
                a = a * (dropped >= 0.10) / 0.90
                b = b * (dropped < 0.86) / 0.86
        h = self.noise(torch.cat([a, b if self.mode != "字" else b * 0], 1))
        return self.out(h), self.total(h).view(-1), self.pair(h)


def validpairs(truth):
    n = truth.T @ truth
    return [(i, j) for i, j in zip(*np.nonzero(n.numpy() >= 10)) if i != j and n[i, i] - n[i, j] >= 10]


def loss(net, chars, emb, labels, pairs, w, tw):
    z, c, b = net(chars, emb)
    v = multiloss(z, labels)
    l = F.binary_cross_entropy_with_logits(z, labels, pos_weight=w) * 20.0
    n = F.binary_cross_entropy_with_logits(c, (labels.sum(1) > 1).float(), pos_weight=torch.tensor(2.0))
    term = 0.0
    if net.mode == "协同":
        reference = labels[:, pairs[:, 0]]
        answer = labels[:, pairs[:, 1]]
        raw = F.binary_cross_entropy_with_logits(b, answer, pos_weight=tw, reduction="none")
        term = (reference * raw).sum() / reference.sum().clamp_min(1.0)
    return 0.75 * v + 0.25 * l + 0.25 * n + 0.55 * term


@torch.inference_mode()
def run_model(net, q, x):
    net.eval()
    accum = []
    for a in range(0, len(q), 112):
        accum.append(tuple(z.sigmoid().numpy() for z in net(q[a : a + 112], x[a : a + 112])))
    p, t, m = (np.concatenate(a, 0) for a in zip(*accum))
    return p, t, m


def recheck(p, m, pairs, tweak=True):
    z = p.copy()
    if tweak:
        top = p.argmax(1)
        for k, (i, j) in enumerate(pairs):
            ok = top == i
            z[ok, j] = 0.55 * p[ok, j] + 0.45 * m[ok, k]
    return z


def run(ver, mode, seed, key="小鹰+", fold=-1, epochs=14):
    name = f"{ver}_{mode}_{seed}_{key}" + (f"_{fold}" if fold >= 0 else "")
    out = WORK / SUB
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    if (out / (name + ".json")).exists():
        print("缓存", name)
        return
    torch.set_num_threads(1)
    rows, tr, va = splits(fold, ver)
    xs = allx(key)[:, 0] if key != "字" else torch.ones(len(rows), 8)
    tr_x = xs[tr]
    center = tr_x.mean(0)
    scale = tr_x.std(0).clamp_min(0.002)
    x = (xs - center) / scale
    g = torch.from_numpy(y(rows)).float()
    Y = g[tr]
    voc = {c: i + 2 for i, c in enumerate(sorted(set("".join(clean(rows[k]["input"]) for k in tr))))}
    pairs = [(int(i), int(j)) for i, j in validpairs(Y)]
    pr = torch.tensor(pairs)
    freq = Y.T @ Y
    w = ((len(tr) - Y.sum(0)) / Y.sum(0).clamp_min(1)).sqrt().clamp(1, 8)
    tc = freq[pr[:, 0], pr[:, 1]]
    tw = ((freq[pr[:, 0], pr[:, 0]] - tc) / tc).sqrt().clamp(0.4, 5.0)
    torch.manual_seed(seed)
    q = [encode(s, voc) for s in txt(rows)]
    rng = np.random.default_rng(seed)
    net = Reader(len(voc) + 2, x.shape[1], pairs, mode)
    bias = ((w * Y.sum(0) + 0.5) / (len(tr) - Y.sum(0) + 0.5)).log().clamp(-8, 4)
    with torch.no_grad():
        net.out.bias.copy_(bias)
        net.total.bias.fill_(float(torch.logit((Y.sum(1) > 1).float().mean())))
        net.pair.bias.copy_(((tw * tc) / (freq[pr[:, 0], pr[:, 0]] - tc)).log())
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.012)
    ramp = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00025)
    lens = np.array(list(map(len, q)))
    history = []
    step = 0
    digest = hashlib.sha256()
    for epoch in range(epochs):
        order = rng.permutation(tr)
        net.train()
        batches = []
        for sub in np.array_split(order, 6):
            batches.extend(
                np.array_split(sub[np.argsort(lens[sub], kind="stable")], 13 if fold == -1 else 9)
            )
        rng.shuffle(batches)
        values = []
        for ix in batches:
            digest.update(ix.tobytes())
            opt.zero_grad(set_to_none=True)
            v = loss(net, [q[i] for i in ix], x[ix], g[ix], pr, w, tw)
            v.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            values.append(v.item())
            step += 1
        ramp.step()
        history.append(round(float(np.mean(values)), 5))
        if epoch in (0, 6):
            print("训练", name, epoch + 1, round(time.monotonic() - t0, 1), history[-1], flush=True)
    p, t, m = run_model(net, [q[i] for i in va], x[va])
    z = recheck(p, m, pairs, mode == "协同")
    gold = g[va].numpy().astype(bool)
    rec = dict(
        name=name,
        训练集=ver,
        样本数=len(tr),
        词表=len(voc),
        方法=mode,
        编码器=key,
        批次哈希=digest.hexdigest(),
        种子=seed,
        更新=step,
        损失=history,
        参数=sum(a.numel() for a in net.parameters()),
        搭配=pairs,
        直接=probe(gold, p),
        复查=probe(gold, z),
        秒=round(time.monotonic() - t0, 1),
    )
    if fold == -1:
        torch.save(
            dict(config=rec, vocab=voc, paths=LAB, center=center, scale=scale, state=net.state_dict()),
            out / (name + ".pt"),
        )
    dump(out / (name + ".json"), rec)
    np.savez_compressed(out / (name + ".npz"), pos=va, p=p, count=t, pair=m, z=z)
    print("完成", name, step, rec["秒"], rec["直接"]["ok"], rec["复查"], flush=True)


@torch.inference_mode()
def infer(name, texts, xs):
    rec = torch.load(lookup(SUB / (name + ".pt")), map_location="cpu", weights_only=True)
    c = rec["config"]
    voc = rec["vocab"]
    assert rec["paths"] == LAB
    net = Reader(len(voc) + 2, len(rec["center"]), c["搭配"], c["方法"])
    net.load_state_dict(rec["state"])
    x = xs if c["编码器"] != "字" else torch.ones((len(texts), 8))
    p, t, m = run_model(net, [encode(s, voc) for s in texts], (x - rec["center"]) / rec["scale"])
    return p, t, recheck(p, m, c["搭配"], c["方法"] == "协同")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        v, mode, seeds, *opts = arg.split(":")
        for seed in SEEDS if seeds == "all" else (int(seeds),):
            run(v, mode, seed, opts[0] if opts else "小鹰+", int(opts[1]) if len(opts) > 1 else -1)
