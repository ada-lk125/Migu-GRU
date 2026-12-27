"""仅汇总开发及折外诊断，不读取独立题。对每个开发候选记录各种子及均值。"""

import gzip, json
import numpy as np
from GRU.训练 import ROOT, OUT, SEEDS, BASE, DEV, read, sha, ids, PATHS
from 实验.交叉验证 import truth, report
from GRU.融合 import mask, decode

RESULT = ROOT / "结果"


def alt(rows, dev, folder, seed):
    byid = {r["id"]: i for i, r in enumerate(rows)}
    z = np.full((len(rows), 80), np.nan, dtype="f")
    for f in ["R"] if dev else ["K0", "K1", "K2"]:
        with np.load(ROOT / "data" / folder / f"{f}-{seed}.npz") as d:
            ix = [byid[k] for k in d["id"]]
            assert all(dev or f == "K" + str(rows[i]["fold"]) for i in ix)
            assert np.isnan(z[ix]).all()
            z[ix] = d["prob"]
    assert np.isfinite(z).all()
    return z


def extract(rows, label, seed):
    with np.load(OUT / f"{label}-{seed}.npz") as d:
        assert list(d["id"]) == [r["id"] for r in rows]
        data = {k: d[k] for k in d.files if k != "id"}
    for name in ("卷积", "语义"):
        data[name] = alt(rows, label == "开发", name, seed)
    return data


def choices(d):
    z = {k: v for k, v in d.items() if v.dtype == bool}
    for m in ["卷积", "语义", "parallel", "prob"]:
        z[{"parallel": "路径均分", "prob": "融合均分"}.get(m, m)] = mask(
            decode(d[m], 0.35 if m == "prob" else 0.4)
        )
    for k, v in {
        "融合与卷积": (d["prob"] + d["卷积"]) / 2,
        "融合与语义": (d["prob"] + d["语义"]) / 2,
        "三路均分": (d["prob"] + d["语义"] + d["卷积"]) / 3,
        "三路加权": 0.5 * d["prob"] + 0.25 * (d["语义"] + d["卷积"]),
    }.items():
        for t in (0.35, 0.4, 0.5):
            z[k + str(t)] = mask(decode(v, t))
    return z


def metrics(y, p, ref):
    ok = (p == y).all(1)
    base = (ref == y).all(1)
    c = (p & y).sum(0)
    n = (p.astype(int) + y).sum(0)
    return report(y, p) + [
        int((ok & ~base).sum()),
        int((~ok & base).sum()),
        round(float(2 * c.sum() / n.sum()), 5),
        round(float((2 * c[n > 0] / n[n > 0]).mean()), 5),
    ]


def subgroups(rows):
    if "fold" not in rows[0]:
        return {}
    labels = [tuple(ids(r)) for r in rows]
    seen = {i: {l for r, l in zip(rows, labels) if r["fold"] != i} for i in range(3)}
    available = {i: set().union(*s) for i, s in seen.items()}
    return {
        "新组合": np.array(
            [
                len(y) > 1 and set(y) <= available[r["fold"]] and y not in seen[r["fold"]]
                for r, y in zip(rows, labels)
            ]
        ),
        "没写规则和赛制": np.array(
            [
                y == (36,) and "规则" not in r["input"] and "赛制" not in r["input"]
                for r, y in zip(rows, labels)
            ]
        ),
        "只问比分": np.array([y == (3,) for y in labels]),
        "赛程": np.array([y == (2,) for y in labels]),
        "三项以上": np.array([len(y) >= 3 for y in labels]),
        "动作视频": np.array([y == (5, 30) for y in labels]),
        "赛程比分": np.array([y == (2, 3) for y in labels]),
    }


def main():
    RESULT.mkdir(exist_ok=True)
    out = {
        "列": [
            "整题全对",
            "题数",
            "多项漏选",
            "多项数",
            "单项多选",
            "单项数",
            "较同底稿原合并改对",
            "较同底稿原合并改错",
            "Micro-F1",
            "Macro-F1",
        ],
        "训练SHA256": sha(BASE),
        "开发SHA256": sha(DEV),
        "选择": "三个种子均分或多数票，仅按开发集总分、较少漏选、较少多选排序。无正式独立成绩。",
    }
    for label, file in [("开发", DEV), ("折外", BASE)]:
        rows = read(file)
        y = truth(rows)
        data = [extract(rows, label, s) for s in SEEDS]
        means = {k: np.mean([d[k] for d in data], 0) for k in data[0] if data[0][k].dtype != bool}
        choices1 = [choices(d) for d in data]
        avg = choices(means)
        for k in choices1[0]:
            if k not in avg:
                votes = np.mean([v[k] for v in choices1], 0)
                p = votes > 0.5
                p[~p.any(1)] = choices1[0][k][~p.any(1)]
                avg[k] = p
        extended = OUT / f"{label}-校准.npz"
        if extended.exists():
            with np.load(extended) as c:
                assert list(c["id"]) == [r["id"] for r in rows]
                for entry, p in zip(choices1, c["p"]):
                    entry["扩展校准"] = mask(decode(p, 0.35))
                avg["扩展校准"] = mask(decode(c["p"].mean(0), 0.35))
        stats = {}
        out[label] = stats
        for seed, allp in zip([*SEEDS, "三种子"], [*choices1, avg]):
            stats[seed] = {m: metrics(y, p, allp["原合并"]) for m, p in allp.items()}
        if label == "开发":

            def key(k):
                c, _, miss, _, extra = stats["三种子"][k][:5]
                return -c, miss, extra

            chosen = min(stats["三种子"], key=key)
            out["开发首选"] = chosen
        else:
            out["折外分组"] = {
                k: {m: metrics(y[ix], p[ix], avg["原合并"][ix]) for m, p in avg.items()}
                for k, ix in subgroups(rows).items()
            }
            seq, b = avg["顺序"], avg["路径均分"]
            so = (seq == y).all(1)
            bo = (b == y).all(1)
            neither = ~so & ~bo
            out["折外互补"] = {
                "均对": int((so & bo).sum()),
                "仅顺序": int((so & ~bo).sum()),
                "仅路径": int((~so & bo).sum()),
                "均错": int(neither.sum()),
                "均错但并集对": int((neither & ((seq | b) == y).all(1)).sum()),
            }
        # 逐题保留模型实际输出和发生分歧的路径分数，完整目录由原始标签约束。
        selected = {
            "同底稿原合并": "原合并",
            "顺序": "顺序",
            "并行": "路径均分",
            "并集": "两路并集",
            "轻量": "融合均分",
            "候选": "三路加权0.35",
        }
        if "扩展校准" in avg:
            selected["扩展校准"] = "扩展校准"
        if chosen != selected["候选"]:
            selected["本次开发首选"] = chosen
        score = 0.5 * means["prob"] + 0.25 * (means["卷积"] + means["语义"])
        with gzip.open(RESULT / f"{label}对照.jsonl.gz", "wt") as f:
            for i, r in enumerate(rows):
                rec = dict(r)
                seen = set(ids(r))
                for k, m in selected.items():
                    ix = np.flatnonzero(avg[m][i]).tolist()
                    rec[k] = [PATHS[j] for j in ix]
                    seen.update(ix)
                rec["分数_轻量卷积语义候选"] = {
                    PATHS[j]: [
                        round(float(a[i, j]), 5)
                        for a in (means["prob"], means["卷积"], means["语义"], score)
                    ]
                    for j in sorted(seen)
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(label, chosen)
        for name, vals in stats["三种子"].items():
            print(name, vals[:8])
        np.savez_compressed(OUT / f"{label}-三种子.npz", id=[r["id"] for r in rows], **avg)
    (RESULT / "研究统计.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
