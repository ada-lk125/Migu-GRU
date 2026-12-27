"""开发选型与推理。绝不读回归答案。"""

import gzip, json, numpy as np, sys, torch
from GRU.训练 import ROOT, read, DEV, PATHS
from GRU.融合 import mask, decode
from 实验.候选学习 import inputs, choices, live, Pipeline
from 实验.交叉验证 import truth, report
from 实验.回归200 import OUT
from 预测 import make, paths


def ranks(r):
    return (-r[0], r[2], r[4])


def arr(a):
    return mask([[PATHS.index(q) for q in row] for row in a]).astype("f")


def selected(subsets, d, truths):
    res = {}
    for key, val in subsets.items():
        assert np.isfinite(val).all() and val.shape == truths.shape
        for t in (0.25, 0.35, 0.45, 0.55):
            res[key + "@" + str(t)] = report(truths, mask(decode(val, t)))
    win = min(res, key=lambda m: ranks(res[m]))
    d.update(入围=win, 成绩=res[win], 所有配置=res)
    return win


def blends(f, base, sem, tuned):
    # 各个矩阵均为每个路径的分数。额外的融合权重固定，不用200题搜索。
    return {
        "新旧均分": (f + sem + tuned) / 3,
        "偏重融合": 0.60 * f + 0.20 * sem + 0.20 * tuned,
        "两路语义": (sem + tuned) / 2,
        "引入A3": 0.45 * f + 0.25 * base + 0.15 * sem + 0.15 * tuned,
        "语义与融合": 0.5 * f + 0.5 * tuned,
        "只融合": f,
    }


def mix(five, six):
    a = {"本地" + k: v for k, v in choices(five).items()}
    if six is not None:
        a.update({"含IBM" + k: v for k, v in choices(six).items()})
    return a


def rank_result(tag, options, scores, d):
    from 实验.答案判别 import apply

    return paths(apply(options, scores, d["阈值"]))


def choose_dev():
    dev = read(DEV)
    y = truth(dev)
    with gzip.open(ROOT / "结果/开发对照.jsonl.gz", "rt") as stream:
        old = [json.loads(row) for row in stream]
    assert [q["id"] for q in dev] == [q["id"] for q in old]
    a3 = arr([q["A3"] for q in old])
    d = {}
    for k in ("关键词", "A3", "轻量", "候选"):
        d[k] = dict(成绩=report(y, arr([q[k] for q in old]).astype(bool)))
    probs = inputs("开发", False)
    has = (ROOT / "结果/语义新/开发.npy").is_file()
    six = inputs("开发") if has else None
    x = mix(probs, six)
    win = selected(x, d.setdefault("路径融合", {}), y).split("@")[0]
    cfg = json.loads((OUT / "语义微调/训练.json").read_bytes())
    tuned = np.load(OUT / f"语义微调/开发{cfg['选中']}.npy").mean(0)
    d["微调BGE"] = dict(成绩=report(y, mask(decode(tuned, cfg["阈值"]))))
    if has:
        sem = six[:, :, -1]
        ibm = {
            name: np.load(
                ROOT / "结果/语义新" / ("开发" + ("-" + name if name != "融合" else "") + ".npy")
            )
            for name in ["融合", "中层", "首词", "末层", "分类", "近邻"]
        }
        selected(ibm, d.setdefault("Granite", {}), y)
    else:
        sem = probs[:, :, 3]
    selected(blends(x[win], a3, sem, tuned), d.setdefault("综合融合", {}), y)
    for name in ["Qwen", "Gemma", "Gemma示例"]:
        p = OUT / (name + "开发.json")
        if p.exists():
            cfg = json.loads(p.read_bytes())
            d[name] = dict(成绩=cfg["结果"][str(cfg["阈值"])], 阈值=cfg["阈值"])
    if (ROOT / "结果/多选/选择.json").exists():
        from 实验.多选 import make as mu

        pred = mu()([r["input"] for r in dev])
        d["并行GRU"] = dict(成绩=report(y, arr(pred).astype(bool)))
    if (ROOT / "结果/标签描述/开发预测.jsonl").exists():
        rows = read(ROOT / "结果/标签描述/开发预测.jsonl")
        opts = {k: report(y, arr([r[k] for r in rows]).astype(bool)) for k in rows[0] if k != "id"}
        d["GLiClass"] = dict(成绩=min(opts.values(), key=ranks), 结果=opts)
    methods = ["关键词", "A3", "轻量", "候选", "并行GRU", "微调BGE", "路径融合", "综合融合"]
    for group in [("Granite",), ("GLiClass",), ("Qwen",), ("Gemma", "Gemma示例")]:
        ok = [k for k in group if k in d and d[k]["成绩"][0] >= 61]
        if ok:
            methods.append(min(ok, key=lambda k: ranks(d[k]["成绩"])))
    assert all(k in d for k in methods)
    return dict(方法=methods, 开发首选=min(methods, key=lambda k: ranks(d[k]["成绩"])), 开发=d)


def getsetting(q):
    name, t = q["入围"].split("@")
    return name, float(t)


def convert(p, t):
    return paths(decode(p, t))


def runlight(texts, plan, branch=None, cache=None, evidence=False):
    """按需加载选中分支，不从回归记录查原话。"""
    if branch in ["关键词", "A3", "轻量", "候选"]:
        return {branch: make(branch)(texts)}
    if branch == "并行GRU":
        from 实验.多选 import make as mu

        return {branch: mu()(texts)}
    if branch == "Granite":
        from 实验.语义新 import make as sem

        label, t = getsetting(plan["开发"]["Granite"])
        return {branch: convert(sem().components(texts)[label], t)}
    from 实验.语义微调 import Predictor

    if branch == "微调BGE":
        return {branch: Predictor()(texts)}
    choice, t = getsetting(plan["开发"]["路径融合"])
    pick, m = getsetting(plan["开发"]["综合融合"])
    has = "Granite" in plan["开发"]
    need = has and (
        choice.startswith("含IBM")
        or branch is None
        or (branch != "路径融合" and pick not in ["只融合", "语义与融合"])
    )
    cache = cache or Pipeline(need)
    x = live(texts, need, cache)
    z = choices(x if choice.startswith("含IBM") else x[:, :, :5])[
        choice.removeprefix("本地").removeprefix("含IBM")
    ]
    res = {"路径融合": convert(z, t)}
    if branch == "路径融合":
        return res
    if need and "Granite" in plan["方法"] and branch is None:
        component, threshold = getsetting(plan["开发"]["Granite"])
        res["Granite"] = convert(cache.components[component], threshold)
    if branch is None or pick == "引入A3":
        res["A3"] = cache.a3(texts)
    base = arr(res["A3"]) if "A3" in res else 0
    sem = x[:, :, -1] if need else x[:, :, 3]
    p = 0
    if branch is None or pick != "只融合":
        if cache.tuned is None:
            cache.tuned = Predictor()
        tuned = cache.tuned
        p = tuned.scores(texts)
        res["微调BGE"] = convert(p, tuned.cfg["阈值"])
    final = blends(z, base, sem, p)[pick]
    res["综合融合"] = convert(final, m)
    if evidence:
        np.savez_compressed(OUT / "路径分数.npz", channels=x, path=z, final=final, tuned=p)
    return res


def single(name, texts, plan, evidence=False):
    if name not in ["Qwen", "Gemma", "Gemma示例", "GLiClass"]:
        return runlight(texts, plan, name)[name]
    if name == "GLiClass":
        from 实验.标签描述 import make as gli

        return gli()(texts)
    from 实验.答案判别 import Rank, Gem, pools

    opts = pools(texts)
    scores = (
        Rank().rank(texts, opts) if name == "Qwen" else Gem().rank(texts, opts, name == "Gemma示例")
    )
    if evidence:
        from 实验.回归200 import dump

        dump(OUT / (name + "候选.json"), dict(候选=opts, 分数=scores))
    return rank_result(name, opts, scores, plan["开发"][name])


def persistent():
    """返回常驻内存的综合融合，专用于这一路的单题计时。"""
    plan = json.loads((OUT / "选择.json").read_bytes())
    engine = Pipeline(True)
    return lambda texts: runlight(texts, plan, "综合融合", engine)["综合融合"]


def answer(texts, method=None):
    plan = json.loads((OUT / "选择.json").read_bytes())
    return single(method or plan["开发首选"], texts, plan)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "select":
        from 实验.回归200 import dump

        plan = choose_dev()
        for k, v in plan["开发"].items():
            print(k, v["成绩"], v.get("入围", ""))
        print("开发首选", plan["开发首选"])
        dump(OUT / "选择.json", plan)
    else:
        print(
            json.dumps(
                answer([sys.argv[1]], sys.argv[2] if len(sys.argv) > 2 else None)[0], ensure_ascii=False
            )
        )
