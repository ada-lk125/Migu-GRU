"""只用训练折及开发集做选择。用相同的初始种子、骨干和头结构核对补样与改标。"""

from .向量学习 import torch, np, SEEDS, allx, run, splits, WORK, OUT, js, dump, probe, y


def check(name):
    vals = [dict(np.load(WORK / "向量" / f"{name}-{fold}.npz")) for fold in range(3)]
    s = np.concatenate([v["pos"] for v in vals])
    k = s.argsort()
    assert len(np.unique(s)) == len(s) == 9952
    pool, idx, dev = splits()
    assert set(s) == set(idx)
    g = y(pool)[s[k]]
    p = np.concatenate([v["p"] for v in vals], axis=1)[:, k]
    out = {str(seed): probe(g, pp) for seed, pp in zip(SEEDS, p)}
    out["均分"] = probe(g, p.mean(0))
    seen = s[k] < 9896
    out["原集均分"] = probe(g[seen], p.mean(0)[seen])
    out["新增均分"] = probe(g[~seen], p.mean(0)[~seen])
    return out


def execute():
    torch.set_num_threads(1)
    plan = [("小鹰+", "0", "lse", v) for v in ("原", "补", "校", "清")] + [
        ("小鹰+", "02", "joint", "清"),
        ("小鹰", "0", "lse", "清"),
        ("小鹰+", "0", "bce", "清"),
    ]
    table = {}
    X, key0 = None, None
    for fold in (-1, 0, 1, 2):
        for key, mode, kind, v in plan:
            name = "-".join((key, mode, kind, v))
            if key != key0:
                X = allx(key)
                key0 = key
            p = WORK / "向量" / (name + ("" if fold < 0 else f"-{fold}") + ".json")
            if p.exists() and all(str(s) in js(p)["scores"] for s in SEEDS):
                record = js(p)
            else:
                record = run(key, mode, kind, fold, SEEDS, v, X)
            table.setdefault(name, {})[str(fold)] = record
            if fold == 2:
                table[name]["折外"] = check(name)
            dump(OUT / "冻结向量对照.json", table)


if __name__ == "__main__":
    execute()
