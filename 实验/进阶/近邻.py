"""只检索来自训练区的标注原话。编码器固定，库中没有开发题或测评题。"""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .共用 import (
    LAB,
    OUT,
    DATA,
    WORK,
    read,
    txt,
    ids,
    rawkey,
    norm,
    y,
    metrics,
    dump,
    js,
    sha,
    sets,
    decode,
    lookup,
    dev,
)
from .向量学习 import splits, probe
from .表征 import allx, textvec

LIB = Path("近邻")
SAVED = LIB / "语义库.npz"


def tokens(t):
    s = rawkey(t)
    if not s:
        s = norm(t)
    s = "^" + s + "$"
    return {s[i : i + l] for l in (1, 2, 3) for i in range(len(s) - l + 1)}


def sparse(train, test):
    inv = defaultdict(list)
    for i, s in enumerate(train):
        for k in tokens(s):
            inv[k].append(i)
    weight = {
        k: (np.log(1 + (len(train) + 2) / (len(v) + 1)) ** 1.25) * (0.7 if len(k) == 1 else 1.0)
        for k, v in inv.items()
    }
    norm2 = np.zeros(len(train), np.float32)
    for k, j in inv.items():
        norm2[j] += weight[k]
    x = np.zeros((len(test), len(train)), np.float32)
    for i, q in enumerate(test):
        div = 0.0
        for k in sorted(tokens(q)):
            if k in inv:
                x[i, inv[k]] += weight[k]
                div += weight[k]
        if div:
            x[i] /= np.sqrt(div * norm2.clip(min=1.0e-3))
    return torch.from_numpy(x)


def pack():
    rows, ii, _ = splits(-1, "清")
    table = {"ids": np.array([rows[i]["id"] for i in ii])}
    for n in ("小鹰+", "小鹰", "bge"):
        table[n] = allx(n)[ii, 0].half().numpy()
    p = WORK / SAVED
    p.parent.mkdir(exist_ok=True)
    np.savez_compressed(p, **table)
    print("近邻库", p.stat().st_size, sha(p), flush=True)
    return table


def search(rows, Q, tbl, T, keys=("小鹰+", "小鹰", "bge"), k=25, cohort=False, offset=0):
    # 余弦相似度先对齐各自的分布。无监督向量平均，同分时优先保留库的原顺序。
    out = []
    for nb, name in enumerate(keys):
        r = torch.as_tensor(tbl[name], dtype=torch.float32)
        z = torch.as_tensor(T[name], dtype=torch.float32)
        center = r.mean(0)
        dot = F.normalize(z - center, dim=1) @ F.normalize(r - center, dim=1).T
        out.append(dot)
    char = sparse(txt(rows), Q)
    avg = sum(out) / len(out)
    hybrid = avg * 0.78 + char * 0.22
    result = {}
    for name, sim in [("语义", avg), ("字面", char), ("合用", hybrid)]:
        if cohort:
            same = np.flatnonzero(np.array([q["fold"] for q in rows]) == offset)
            sim[:, same] = -1e4
        s, idx = sim.topk(k, dim=1)
        assert np.isfinite(s.numpy()).all()
        result[name] = dict(sim=s.numpy(), idx=idx.numpy())
    return result


def query(texts, pack_=None, emb=None):
    pack_ = dict(np.load(lookup(SAVED))) if pack_ is None else pack_
    data = read(DATA / "复核训练集.jsonl")
    assert list(pack_["ids"]) == [q["id"] for q in data]
    keys = [k for k in pack_ if k != "ids"]
    if emb is None:
        emb = {k: textvec(k, texts)[:, 0] for k in keys}
    return data, search(data, texts, pack_, emb, keys)


def refer(rows, neighbors, n=6):
    # 既保留最接近的要求，也提供相邻的异类。不给测试题套标准答案。
    all_refs = []
    for idx in neighbors["idx"]:
        seen = Counter()
        v = []
        rest = []
        for k in idx:
            r = rows[int(k)]
            z = ids(r)
            if len(r["input"]) > 88:
                continue
            if seen[z] < 2:
                v.append(int(k))
            else:
                rest.append(int(k))
            seen[z] += 1
            if len(v) == n:
                break
        all_refs.append((v + rest)[:n])
    return all_refs


def votes(rows, neighbors, n=15, t=0.06):
    z = y(rows)[neighbors["idx"][:, :n]]
    sim = neighbors["sim"][:, :n]
    w = np.exp((sim - sim.max(1)[:, None]) / t)
    w /= w.sum(1, keepdims=True)
    return (w[:, :, None] * z).sum(1)


def build():
    torch.set_num_threads(1)
    table = pack()
    clean = read(DATA / "复核训练集.jsonl")
    d = dev()
    gold = y(d)
    embs = {key: allx(key)[splits()[2], 0] for key in table if key != "ids"}
    rows, items = query(txt(d), table, embs)
    report = {}
    save = {}
    res = {}
    for key, v in items.items():
        report[key] = {}
        for n, t in [(1, 0.06), (7, 0.06), (21, 0.085)]:
            score = votes(rows, v, n, t)
            report[key][str(n)] = probe(gold, score)
            save[key + str(n)] = score
        res[key] = refer(rows, v)
    print({m: [r["ok"] for r in z.values()] for m, z in report.items()}, flush=True)
    np.savez_compressed(WORK / LIB / "开发.npz", **save)
    dump(WORK / LIB / "示例.json", res)
    # 每条训练例只查同折之外的训练例。词权、中心化和标签均只用其余两折。
    cross = {k: np.zeros((len(clean), len(LAB)), np.float32) for k in items}
    fold = np.array([q["fold"] for q in clean])
    for f in (0, 1, 2):
        ix = np.flatnonzero(fold != f)
        h = np.flatnonzero(fold == f)
        rows = [clean[i] for i in ix]
        tbl = {k: table[k][ix] for k in embs}
        for block in np.array_split(h, 12):
            tests = [clean[i]["input"] for i in block]
            embed = {k: table[k][block] for k in embs}
            sub = search(rows, tests, tbl, embed)
            for key, v in sub.items():
                cross[key][block] = votes(rows, v, 21, 0.085)
        print("检索折外", f, flush=True)
    for key in cross:
        report[key]["折外"] = probe(y(clean), cross[key])
    np.savez_compressed(WORK / LIB / "折外.npz", ids=table["ids"], **cross)
    dump(OUT / "检索对照.json", report)


if __name__ == "__main__":
    build()
