"""双向 GRU、独立路径注意力与顺序分支。外折 i 的内层模型只看另外一折，避免二层训练串题。"""

import argparse, hashlib, json, math, random, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from GRU.模型 import PathGRU
from GRU.路径 import Attention
from GRU.预处理 import encode, clean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "数据/训练集.jsonl"
DEV = ROOT / "数据/开发集.jsonl"
OUT = ROOT / "data/拟合"
PATHS = json.loads((ROOT / "GRU/目录.json").read_text())
SEEDS = (42, 43, 44)


def read(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def ids(r):
    return sorted(PATHS.index(p) for p in r["target"].splitlines())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build(v, k):
    n = len(v) + 2
    if k == "seq":
        return PathGRU(n, len(PATHS))
    return Attention(n, k)


def load(file):
    c = torch.load(file, map_location="cpu", weights_only=True)
    assert list(c["paths"]) == PATHS
    net = build(c["vocab"], c["kind"])
    net.load_state_dict(c["state"])
    return net.eval(), c["vocab"]


def validate(rows):
    assert len({r["id"] for r in rows}) == len(rows) and {r["fold"] for r in rows} == {0, 1, 2}
    from 数据封存 import fingerprint, tags

    blocked = set()
    for r in read(DEV):
        blocked.update(tags(r) if "session" in r else {fingerprint(r["input"])})
    lock = ROOT / "数据/封存.json"
    if lock.is_file():
        blocked.update(json.loads(lock.read_bytes())["禁回训哈希"])
    folds = {}
    for r in rows:
        assert ids(r) and len(set(ids(r))) == len(ids(r)) and clean(r["input"])
        keys = tags(r) if "session" in r else {fingerprint(r["input"])}
        if blocked & keys:
            raise ValueError("与开发或封存组重叠 " + r["id"])
        for key in keys:
            if folds.setdefault(key, r["fold"]) != r["fold"]:
                raise ValueError("同组跨折 " + r["id"])


def select(rows, name):
    if name == "R":
        return rows, []
    i = int(name[1])
    test = lambda r: (r["fold"] == i) == name.startswith("K")
    return [r for r in rows if not test(r)], [r for r in rows if test(r)]


def train(rows, kind, seed, epochs):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    v = {c: i + 2 for i, c in enumerate(sorted(set("".join(clean(r["input"]) for r in rows))))}
    qs = [encode(r["input"], v) for r in rows]
    labels = list(map(ids, rows))
    y = torch.zeros(len(rows), len(PATHS))
    for i, ix in enumerate(labels):
        y[i, ix] = 1
    n = y.sum(0)
    w = ((len(rows) - n) / n.clamp_min(1)).sqrt().clamp(1, 8)
    net = build(v, kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    losses = []
    steps = 0
    for epoch in range(epochs):
        ix = list(range(len(rows)))
        rng.shuffle(ix)
        ix.sort(key=lambda i: len(qs[i]) // 6)
        batches = [ix[i : i + 128] for i in range(0, len(ix), 128)]
        rng.shuffle(batches)
        total = 0.0
        for ix in batches:
            q = [qs[i] for i in ix]
            opt.zero_grad()
            loss = (
                net.loss(q, [labels[i] for i in ix])
                if kind == "seq"
                else nn.functional.binary_cross_entropy_with_logits(net(q), y[ix], pos_weight=w)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
            steps += 1
        losses.append(total / len(batches))
    assert steps == math.ceil(len(rows) / 128) * epochs
    return net.eval(), v, steps, losses


@torch.inference_mode()
def forward(net, v, kind, texts):
    qs = [encode(t, v) for t in texts]
    if kind != "seq":
        return {
            kind: torch.cat([net(qs[i : i + 128]) for i in range(0, len(qs), 128)])
            .sigmoid()
            .numpy()
        }
    z = []
    offsets = [0]
    hook = net.output.register_forward_hook(lambda _, a, b: z.append(b.clone()))
    try:
        for q in qs:
            net.predict(q)
            offsets.append(len(z))
    finally:
        hook.remove()
    return dict(seq_logits=torch.cat(z).numpy(), seq_offsets=np.array(offsets))


def job(j):
    torch.set_num_threads(1)
    file, out, split, seed, k, epochs = j
    stem = out / f"{split}-{seed}-{k}"
    ck = stem.with_suffix(".pt")
    sc = stem.with_suffix(".npz")
    tr, val = select(read(file), split)
    meta = dict(kind=k, seed=seed, split=split, epochs=epochs, train_hash=sha(file), n=len(tr))
    if ck.exists():
        old = torch.load(ck, weights_only=True)
        assert all(old.get(key) == value for key, value in meta.items()), (
            "旧权重来源不符，指定新的输出目录"
        )
        net, v = load(ck)
    else:
        start = time.monotonic()
        net, v, steps, loss = train(tr, k, seed, epochs)
        torch.save(
            dict(
                **meta,
                paths=PATHS,
                vocab=v,
                state=net.state_dict(),
                steps=steps,
                loss=loss,
                seconds=time.monotonic() - start,
            ),
            stem.with_suffix(".tmp"),
        )
        stem.with_suffix(".tmp").replace(ck)
    if val:
        assert not ({r["id"] for r in tr} & {r["id"] for r in val})
        pred = forward(net, v, k, [r["input"] for r in val])
        np.savez_compressed(sc, id=[r["id"] for r in val], **pred)
    print(stem.name, len(tr), len(val), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["I0", "I1", "I2", "K0", "K1", "K2", "R"],
        choices=["I0", "I1", "I2", "K0", "K1", "K2", "R"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--kinds", nargs="+", default=["seq", "B"], choices=["seq", "B"])
    parser.add_argument("--workers", type=int, default=3)
    a = parser.parse_args()
    validate(read(a.data))
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(a.data, a.out, f, s, k, 12) for s in a.seeds for f in a.splits for k in a.kinds]
    with ProcessPoolExecutor(a.workers) as pool:
        list(pool.map(job, jobs))


if __name__ == "__main__":
    main()
