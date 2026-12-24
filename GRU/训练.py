"""从头重训对照。只写入新文件，永不覆盖发布权重。"""

import argparse
import json
import random
from pathlib import Path

from .推理 import HOME
from .模型 import F, PathGRU, SetGRU, decode, nn, torch
from .预处理 import clean, encode

ROOT = HOME.parent
PATHS = json.loads((HOME / "目录.json").read_text())


def read(name):
    with (ROOT / name).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def dataset(version):
    rows = read("最终训练集.jsonl")
    if version == "10123":
        return rows
    by_id = {r["id"]: r for r in rows}
    rows = []
    for d in read("研究/同题.jsonl"):
        r = {**by_id.get(d["id"], {}), **d}
        if version == "old" and "old" in d:
            r["target"] = d["old"]
        rows.append({k: r[k] for k in ("id", "input", "target", "fold")})
    return rows


def make(kind, v):
    if kind == "seq":
        return PathGRU(len(v) + 2, 80)
    return SetGRU(len(v) + 2, 80, kind == "bi")


@torch.inference_mode()
def predict(net, v, texts):
    net.eval()
    qs = [encode(t, v) for t in texts]
    if isinstance(net, PathGRU):
        return [net.predict(q) for q in qs]
    return [
        p for i in range(0, len(qs), 128) for p in decode(net(qs[i : i + 128]), 0.4)
    ]


def train(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    rows = [r for r in dataset(a.data) if r.get("fold", -1) != a.fold or a.fold == -1]
    v = {
        c: i + 2
        for i, c in enumerate(sorted(set("".join(clean(r["input"]) for r in rows))))
    }
    qs = [encode(r["input"], v) for r in rows]
    labels = [sorted(PATHS.index(p) for p in r["target"].splitlines()) for r in rows]
    n = len(rows)
    y = torch.zeros(n, 80)
    for i, ids in enumerate(labels):
        y[i, ids] = 1
    count = y.sum(0)
    weight = ((n - count) / count.clamp_min(1)).sqrt().clamp(1, 8)
    net = make(a.kind, v)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    step = 0
    for epoch in range(a.epochs):
        ix = list(range(n))
        rng.shuffle(ix)
        ix.sort(key=lambda i: len(qs[i]) // 6)
        batches = [ix[i : i + 128] for i in range(0, n, 128)]
        rng.shuffle(batches)
        losses = []
        for b in batches:
            opt.zero_grad()
            q = [qs[i] for i in b]
            if a.kind == "seq":
                loss = net.loss(q, [labels[i] for i in b])
            else:
                z = net(q)
                target = y[b]
                loss = F.binary_cross_entropy_with_logits(z, target, pos_weight=weight)
                if a.rank:
                    # 每个正确路径都要超过本题分数最高的错误路径。
                    mask = target.bool()
                    hard = z.masked_fill(mask, -1e5).amax(1, keepdim=True)
                    loss = loss + 0.04 * F.softplus((hard - z)[mask]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
            step += 1
            if step == a.steps:
                break
        print(epoch + 1, step, sum(losses) / len(losses), flush=True)
        if step == a.steps:
            break
    with Path(a.out).open("xb") as file:
        torch.save(dict(config=vars(a), v=v, paths=PATHS, state=net.state_dict()), file)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", choices=["10123", "old", "revised"], default="revised")
    p.add_argument("--kind", choices=["seq", "par", "bi"], default="par")
    p.add_argument("--fold", type=int, choices=[-1, 0, 1, 2], default=-1)
    p.add_argument("--rank", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if (
        a.epochs < 1
        or a.steps < 0
        or (a.fold >= 0 and a.data == "10123")
        or (a.rank and a.kind == "seq")
        or Path(a.out).exists()
    ):
        p.error("请检查参数和输出路径，文件不能已存在")
    train(a)
