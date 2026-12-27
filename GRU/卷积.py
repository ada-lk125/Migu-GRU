"""双向 GRU 加局部字卷积。项目根目录运行 python -m GRU.卷积。

默认读取 数据/训练集.jsonl 和 数据/开发集.jsonl。--data 可传训练 JSONL（id、input、target，
交叉验证还需 0/1/2 的 fold）。target 为换行分隔的路径或路径列表。
例如 python -m GRU.卷积 --data 训练.jsonl --splits R --seeds 42 --out data/新卷积

每个折和种子输出 .pt（模型、词表、目录、训练配置）和 .npz（id、paths、
logits、prob）。K0/K1/K2 只预测对应留出折，I0/I1/I2 只用对应折训练并预测其余两折，R 只预测开发组。
复用示例 net, vocab = load("data/卷积/R-42.pt")，predict(net, vocab, [问题])。
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence

from .模型 import HIDDEN, SetGRU, decode
from .预处理 import clean, encode

ROOT = Path(__file__).resolve().parent.parent
PATHS = json.loads((ROOT / "GRU/目录.json").read_text(encoding="utf-8"))
WIDTHS = (2, 3)
THRESHOLD = 0.4


class ConvGRU(SetGRU):
    """在原双向末状态分数上叠加多宽度卷积的全局最大池化分数。"""

    def __init__(self, n_chars, n_paths):
        super().__init__(n_chars, n_paths, bi=True)
        self.conv = nn.ModuleList(nn.Linear(k * HIDDEN, HIDDEN) for k in WIDTHS)
        self.local = nn.Linear(len(WIDTHS) * HIDDEN, n_paths, bias=False)
        nn.init.zeros_(self.local.weight)  # 第一步与同种子的双向基线完全一致。

    def forward(self, questions):
        x = pad_sequence(questions, batch_first=True)
        emb = self.embedding(x)
        packed = pack_padded_sequence(
            emb, [len(q) for q in questions], batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        base = self.head(hidden.transpose(0, 1).flatten(1))

        # 滑窗共享线性映射等价于步长 1 的一维卷积，右补零，忽略从填充位起始的窗口。
        pad = F.pad(emb, (0, 0, 0, max(WIDTHS) - 1))
        mask = x.eq(0).unsqueeze(-1)
        pooled = []
        for k, layer in zip(WIDTHS, self.conv):
            windows = pad.unfold(1, k, 1)[:, : x.size(1)].transpose(2, 3).flatten(2)
            z = layer(windows).masked_fill(mask, -torch.inf)
            pooled.append(z.amax(1).relu())
        return base + self.local(torch.cat(pooled, dim=1))


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["paths"] != PATHS or tuple(ck["config"]["widths"]) != WIDTHS:
        raise ValueError("路径目录或卷积宽度不一致")
    vocab = ck["vocab"]
    net = ConvGRU(len(vocab) + 2, len(PATHS))
    net.load_state_dict(ck["state"])
    return net.eval(), vocab


@torch.inference_mode()
def logits(net, vocab, texts):
    net.eval()
    qs = [encode(t, vocab) for t in texts]
    if not qs:
        return torch.empty(0, len(PATHS))
    return torch.cat([net(qs[i : i + 128]) for i in range(0, len(qs), 128)])


def predict(net, vocab, texts, threshold=THRESHOLD):
    """返回每题选中的路径编号列表，按目录升序，空集回退最高分。"""
    return decode(logits(net, vocab, texts), threshold)


def data(path=ROOT / "数据/训练集.jsonl"):
    with Path(path).open(encoding="utf-8") as f:
        rows = [json.loads(s) for s in f if s.strip()]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("数据为空或 id 重复")
    return rows


def train(rows, seed, epochs=12):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    chars = sorted(set("".join(clean(r["input"]) for r in rows)))
    vocab = {c: i + 2 for i, c in enumerate(chars)}
    qs = [encode(r["input"], vocab) for r in rows]
    n = len(qs)
    y = torch.zeros(n, len(PATHS))
    for i, r in enumerate(rows):
        t = r["target"]
        labels = t.splitlines() if isinstance(t, str) else t
        if not labels:
            raise ValueError(f"训练标签为空 {r['id']}")
        y[i, [PATHS.index(p) for p in labels]] = 1
    counts = y.sum(0)
    weight = ((n - counts) / counts.clamp_min(1)).sqrt().clamp(1, 8)
    net = ConvGRU(len(vocab) + 2, len(PATHS))
    batch, lr, clip = 128, 0.003, 3
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    losses = []
    trace = hashlib.sha256()
    for _ in range(epochs):
        ix = list(range(n))
        rng.shuffle(ix)
        ix.sort(key=lambda i: len(qs[i]) // 6)
        batches = [ix[i : i + batch] for i in range(0, n, batch)]
        rng.shuffle(batches)
        trace.update(str(batches).encode())
        total = 0
        for b in batches:
            opt.zero_grad()
            z = net([qs[i] for i in b])
            loss = F.binary_cross_entropy_with_logits(z, y[b], pos_weight=weight)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        losses.append(total / len(batches))
    digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode())
    config = dict(
        seed=seed,
        epochs=epochs,
        batch=batch,
        lr=lr,
        clip=clip,
        widths=WIDTHS,
        threshold=THRESHOLD,
        n=n,
        loss=losses,
        train=digest.hexdigest(),
        batches=trace.hexdigest(),
        torch=str(torch.__version__),
        params=sum(p.numel() for p in net.parameters()),
    )
    return net.eval(), vocab, config


def run(rows, split, seed, epochs, out, dev):
    stem = out / f"{split}-{seed}"
    pt, npz = stem.with_suffix(".pt"), stem.with_suffix(".npz")
    if pt.exists() or npz.exists():
        raise FileExistsError(f"已存在 {stem} 的输出，请指定新目录")
    if split == "R":
        tr, te = rows, data(dev)
    else:
        if {r.get("fold") for r in rows} != {0, 1, 2}:
            raise ValueError("训练数据需要完整三折折号")
        fold = int(split[1])
        tr = [r for r in rows if r["fold"] != fold]
        te = [r for r in rows if r["fold"] == fold]
        if split.startswith("I"):
            tr, te = te, tr
    if not {r["id"] for r in tr}.isdisjoint(r["id"] for r in te):
        raise ValueError("训练与评估 id 交叉")
    start = time.monotonic()
    net, vocab, config = train(tr, seed, epochs)
    config.update(split=split, seconds=round(time.monotonic() - start, 2))
    z = logits(net, vocab, [r["input"] for r in te])
    if not z.isfinite().all():
        raise ValueError("分数异常")
    with pt.open("xb") as f:
        torch.save(dict(state=net.state_dict(), vocab=vocab, paths=PATHS, config=config), f)
    with npz.open("xb") as f:
        np.savez_compressed(
            f, id=[r["id"] for r in te], paths=PATHS, logits=z.numpy(), prob=z.sigmoid().numpy()
        )
    print(stem.name, len(tr), len(te), config["seconds"], config["loss"][-1], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "数据/训练集.jsonl")
    p.add_argument("--dev", type=Path, default=ROOT / "数据/开发集.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "data/卷积")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--splits",
        nargs="+",
        choices=["K0", "K1", "K2", "R", "I0", "I1", "I2"],
        default=["K0", "K1", "K2", "R"],
    )
    p.add_argument("--epochs", type=int, default=12)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("训练轮数必须为正")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    rows = data(args.data)
    if all("fold" in r and isinstance(r["target"], str) for r in rows):
        from GRU.训练 import validate

        validate(rows)
    for seed in args.seeds:
        for split in args.splits:
            run(rows, split, seed, args.epochs, args.out, args.dev)
