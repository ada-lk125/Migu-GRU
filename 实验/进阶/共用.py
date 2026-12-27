from pathlib import Path
import json, hashlib, math, re, unicodedata
import numpy as np
from 实验.回归200 import DATA, LAB, ROOT, read, sha
from 数据封存 import fingerprint as fp

OUT = ROOT / "结果/进阶"
CACHE = Path.home() / "Library/Caches/migu-probe"
WORK = CACHE / "study"
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def js(p):
    return json.loads(p.read_bytes())


def dump(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    f = p.with_suffix(p.suffix + ".tmp")
    f.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False) + "\n")
    f.replace(p)


def jl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    f = p.with_suffix(p.suffix + ".tmp")
    f.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))
    f.replace(p)


def ids(r):
    return tuple(sorted(LAB.index(v) for v in r["target"].splitlines()))


def code(r):
    return ",".join(map(str, ids(r)))


def y(rows):
    x = np.zeros((len(rows), len(LAB)), bool)
    for i, q in enumerate(rows):
        x[i, list(ids(q))] = True
    return x


def txt(rows):
    return [r["input"] for r in rows]


def integer(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum())


def base():
    return read(DATA / "训练集.jsonl")


def dev():
    return read(DATA / "开发集.jsonl")


def sets(active):
    return [np.flatnonzero(a).tolist() for a in active]


def decode(p, t=0.4):
    assert np.isfinite(p).all()
    m = p >= t
    m[np.arange(len(m)), np.argmax(p, 1)] = 1
    return m


def metrics(g, p):
    assert p.dtype == bool and g.dtype == bool and p.shape == g.shape
    one = g.sum(1) == 1
    hit = (g == p).all(1)
    return dict(
        n=len(g),
        ok=int(hit.sum()),
        single=int(one.sum()),
        singleok=int(hit[one].sum()),
        multi=int((~one).sum()),
        multiok=int(hit[~one].sum()),
        miss=int((g[~one] & ~p[~one]).any(1).sum()),
        extra=int((p[one].sum(1) > 1).sum()),
    )


def diff(g, p, b, rows):
    right = (g == p).all(1)
    before = (g == b).all(1)
    return {
        k: [rows[i]["id"] for i in np.nonzero(sel)[0]]
        for k, sel in [("改对", right & ~before), ("改错", before & ~right)]
    }


def rawkey(q):
    s = re.sub(
        r"^(?:好的|帮我|请问|请帮忙|想看|给我|查看|查询|我要看|我想|麻烦|查一查|查下|我想知道|请)+",
        "",
        norm(q),
    )
    return re.sub(r"[零〇一二两三四五六七八九十百千万\d]+", "#", s)


def full():
    return read(DATA / "进阶训练集.jsonl")


def extra():
    return full()[len(base()) :]


SEEDS = (42, 43, 44)
DEP = ROOT / "候选/进阶"


def idxs(n, added, seed, turn):
    # 用固定数量的新样本替换原来的随机训练位置，更新步数、各批大小不变。
    ix = np.arange(n)
    if added:
        rng = np.random.default_rng([seed, turn, 817])
        ix[rng.choice(n, added, replace=False)] = n + np.arange(added)
    return ix


def lookup(path):
    if str(path) == "稽核训练集.jsonl" and (DATA / path).exists():
        return DATA / path
    f = DEP / path
    return f if f.exists() else WORK / path
