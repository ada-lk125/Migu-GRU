"""同一中文编码器，分别检验问句整体、按路径对字加权、少见类别重抽、组合训练。"""

import sys, os, math, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from GRU.语义 import load_encoder, check_model, REV
from .共用 import js, dump, y, txt, ROOT, OUT, SEEDS, WORK, LAB, metrics, decode, lookup, ids, DATA, sha
from .向量学习 import splits, multiloss, probe

SUB = Path("中文")


class Predictor(nn.Module):
    def __init__(self, enc, arch):
        super().__init__()
        self.body = enc
        self.arch = arch
        dim = enc.config.hidden_size
        self.depth = 2 if arch == "尾" else len(enc.encoder.layer)
        enc.requires_grad_(False)
        enc.encoder.layer[-self.depth :].requires_grad_(True)
        self.dropout = nn.Dropout(0.15)
        self.output = nn.Linear(dim, 81)
        self.focus = arch not in ["尾", "全"]
        if self.focus:
            self.query = nn.Linear(dim, 80, bias=False)
            self.values = nn.Linear(dim, 80, bias=False)
            nn.init.zeros_(self.values.weight)

    def forward(self, word, mask):
        h = self.body(input_ids=word, attention_mask=mask).last_hidden_state
        avg = (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        z = self.output(self.dropout((h[:, 0] + avg) * 0.5))
        score = z[:, :80]
        if self.focus:
            att = self.query(h).masked_fill(mask[:, :, None].eq(0), -1e4).softmax(1)
            score = score + (self.values(self.dropout(h)) * att).sum(1)
        return score, z[:, 80]


def data(tok, texts):
    return tok(
        texts,
        padding="max_length",
        truncation=True,
        max_length=96,
        return_tensors="pt",
        return_token_type_ids=False,
    )


def batch(d, lens, b, device, net):
    wid = min(96, max(16, math.ceil(lens[b].max() / 16) * 16))
    return net(d.input_ids[b, :wid].to(device), d.attention_mask[b, :wid].to(device))


def predict(model, inputs, device):
    model.eval()
    lens = inputs.attention_mask.sum(1).numpy()
    scores = []
    counts = []
    with torch.inference_mode():
        for b in np.array_split(np.arange(len(lens)), math.ceil(len(lens) / 80)):
            z, c = batch(inputs, lens, b, device, model)
            scores.append(z.cpu())
            counts.append(c.cpu())
    p = torch.cat(scores).sigmoid().numpy()
    C = torch.cat(counts).sigmoid().numpy()
    assert np.isfinite(p).all()
    return p, C


def make_batches(rng, lens, steps, n, mode, g):
    order = rng.permutation(n)
    if mode in ("均衡", "组合"):
        # 只把训练批的一个固定比例替换成训练集中稀有或多标签样本。
        fac = 0.14
        prior = 1 / np.maximum(1, g.sum(0)) ** 0.5
        w = (g * prior[None]).sum(1) ** 0.7
        w /= w.sum()
        swap = rng.choice(n, int(n * fac), replace=False)
        order[swap] = rng.choice(n, len(swap), replace=True, p=w)
    batches = []
    partitions = 8 if steps % 8 == 0 else 4
    for part in np.array_split(order, partitions):
        batches.extend(np.array_split(part[np.argsort(lens[part], kind="stable")], steps // partitions))
    rng.shuffle(batches)
    return batches


def train(ver, arch, seed=42, fold=-1, epochs=6):
    name = f"{ver}-{arch}-{seed}" + ("" if fold < 0 else f"-K{fold}")
    path = WORK / SUB
    path.mkdir(exist_ok=True, parents=True)
    if (path / f"{name}.json").is_file():
        print("缓存", name, flush=True)
        return
    t = time.monotonic()
    check_model()
    rng = np.random.default_rng(seed)
    pool, train, test = splits(fold, ver)
    # 校、清逐题相同，仅监督目标有差异。K 折只在相同的原始标签上评分。
    rows = [pool[i] for i in train]
    val = [pool[i] for i in test]
    g = y(rows)
    gold = y(val)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok, enc = load_encoder()
    torch.manual_seed(seed)
    m = Predictor(enc, arch).to(device)
    d = data(tok, txt(rows))
    dv = data(tok, txt(val))
    lens = d.attention_mask.sum(1).numpy()
    label = torch.from_numpy(g).float()
    body = [
        dict(params=m.body.encoder.layer[-j - 1].parameters(), lr=4.0e-5 * 0.84**j)
        for j in range(m.depth)
    ]
    head = [p for k, p in m.named_parameters() if not k.startswith("body.")]
    opt = torch.optim.AdamW(body + [dict(params=head, lr=0.0017)], weight_decay=0.015)
    steps = 104 if fold < 0 else 72
    iters = steps * epochs
    warm = int(iters * 0.08)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 1) * (0.10 + 0.90 * min(1.0, (iters - i) / (iters - warm)))
    )
    summary = []
    exposures = np.zeros(len(g), int)
    hh = hashlib.sha256()
    print(
        name,
        "训练",
        len(g),
        "测",
        len(gold),
        "设备",
        device,
        "参数",
        sum(p.numel() for p in m.parameters() if p.requires_grad),
        flush=True,
    )
    for epoch in range(epochs):
        m.train()
        losses = []
        for b in make_batches(rng, lens, steps, len(g), arch, g):
            np.add.at(exposures, b, 1)
            hh.update(b.tobytes())
            opt.zero_grad(set_to_none=True)
            z, count = batch(d, lens, b, device, m)
            v = label[b].to(device)
            loss = multiloss(z, v)
            if arch not in ["尾", "全", "聚焦"]:
                loss += 0.45 * F.binary_cross_entropy_with_logits(
                    count, (v.sum(1) > 1).float(), pos_weight=torch.tensor(2.0, device=device)
                )
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            scheduler.step()
            losses.append(loss.detach())
            if (
                device == "mps"
                and len(losses) % 16 == 0
                and torch.mps.driver_allocated_memory() > 2_200_000_000
            ):
                torch.mps.synchronize()
                torch.mps.empty_cache()
        loss = float(torch.stack(losses).mean().cpu().item())
        assert np.isfinite(loss)
        pp, cc = predict(m, dv, device)
        scores = probe(gold, pp)
        summary.append(
            dict(epoch=epoch + 1, loss=round(loss, 5), sec=round(time.monotonic() - t, 1), **scores)
        )
        print(
            name,
            epoch + 1,
            round(loss, 4),
            scores["ok"],
            scores["multiok"],
            scores["extra"],
            summary[-1]["sec"],
            flush=True,
        )
    # 统一压缩后再记录成绩；不挑单种子的最佳一轮。
    state = {k: p.detach().cpu().half() for k, p in m.named_parameters() if p.requires_grad}
    m.load_state_dict(state, strict=False)
    p, c = predict(m, dv, device)
    cfg = dict(
        name=name,
        ver=ver,
        arch=arch,
        seed=seed,
        fold=fold,
        设备=device,
        更新步数=iters,
        批次哈希=hh.hexdigest(),
        训练ID=hashlib.sha256(str([(q["id"], ids(q)) for q in rows]).encode()).hexdigest(),
        条数=len(train),
        多项曝光=int(exposures[g.sum(1) > 1].sum()),
        总曝光=int(exposures.sum()),
        截断=int((lens == 96).sum()),
        原版=REV,
        日志=summary,
        落盘=probe(gold, p),
        参数量=sum(v.numel() for v in state.values()),
    )
    if fold < 0:
        torch.save(dict(state=state, config=cfg), path / f"{name}.pt")
    np.savez_compressed(path / f"{name}.npz", p=p, count=c, pos=test, ids=[r["id"] for r in val])
    dump(path / f"{name}.json", cfg)
    print("完成", name, cfg["落盘"], flush=True)


def infer(name, texts, dev="mps"):
    tok, enc = load_encoder()
    src = torch.load(lookup(SUB / f"{name}.pt"), map_location="cpu", weights_only=True)
    assert src["config"]["原版"] == REV
    net = Predictor(enc, src["config"]["arch"])
    assert {k for k, p in net.named_parameters() if p.requires_grad} == set(src["state"])
    net.load_state_dict(src["state"], strict=False)
    return predict(net.to(dev), data(tok, texts), dev)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for opt in sys.argv[1:]:
        ver, arch, *ss = opt.split(":")
        seed, fold = (int(ss[0]) if ss else 42), (int(ss[1]) if len(ss) > 1 else -1)
        train(ver, arch, seed, fold)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
