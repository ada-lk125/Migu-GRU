"""把各路意见转换为同一张路径得分表。开发筛选和正式推理走同一个函数，不读题号。"""

import numpy as np
from .共用 import dev, txt, decode, y, ids, WORK, OUT, js, dump, sets
from .比较 import tab, lift, indirect, conditional, collect, dev_results, show
from .搭配 import effects
from .入口对照 import heads
from GRU.补选 import combinations, narrow


def repeat(P, sy=None, rule="直判", cut=0.4):
    if sy is None:
        return decode(P, cut)
    if rule == "纠偏":
        return effects(P, sy, cut)
    if rule == "增补":
        return effects(P, sy, cut, 0.58, 0.0)
    return decode(P, cut)


def inherited(texts, choice, a3):
    # 原有组合触发条件保持不变。已有模型本身也选择同一组合时，方可作为补充。
    out = choice.copy()
    for i, (q, b, c) in enumerate(zip(texts, sets(choice), sets(a3))):
        keep = narrow(b, c, combinations(q), trust_parallel=False)
        if set(keep) == set(c) and set(b) < set(c):
            out[i, c] = True
    return out


def a3check(response, a3, marginal, weak=0.17):
    # 只有旧模型认为应多查，且新模型有相同主项、对附加项也有支持时才放行。
    use = (
        ((response & ~a3).sum(1) == 0)
        & (response.sum(1) == 1)
        & (a3.sum(1) > 1)
        & np.all((marginal >= weak) | ~a3, 1)
    )
    return np.where(use[:, None], a3, response)


def neural(P, key):
    if key == "整合":
        return 0.35 * P["小鹰两标"] + 0.35 * P["合读-清-协同"] + 0.30 * P["中文-清-全"]
    if key == "聚合":
        return 0.35 * P["小鹰两标"] + 0.35 * P["合读-清-协同"] + 0.30 * P["中文-清-聚焦"]
    if key == "联习":
        return 0.5 * P["聚合"] + 0.25 * P["叠0.25"] + 0.25 * P["叠0.10"]
    if key == "大均":
        return 0.5 * (P["深鹰合"] + P["深千问合"])
    if key == "通读":
        return 0.40 * P["大均"] + 0.30 * P["合读-清-协同"] + 0.30 * P["中文-清-聚焦"]
    if key == "共识":
        return 0.35 * P["大均"] + 0.20 * P["小鹰两标"] + 0.20 * P["合读-清-协同"] + 0.25 * P["中文-清-全"]
    if key == "新标":
        return 0.5 * P["小鹰再审"] + 0.5 * P["合读-审-协同"]
    if key == "组分":
        return 0.35 * P["整合"] + 0.4 * P["择短3"] + 0.25 * P["三路"]
    if key == "全句":
        return 0.5 * P["上下文"] + 0.25 * P["合读-审-协同"] + 0.25 * P["小鹰再审"]
    if key == "语境合":
        return 0.5 * P["上下文"] + 0.5 * P["整合"]
    return P[key]


def add_derived(P):
    P = P.copy()
    for kind in ("鹰", "千问"):
        if all(("深" + kind + t) in P for t in ("0", "2", "02")):
            P["深" + kind + "合"] = np.mean([P["深" + kind + t] for t in ("0", "2", "02")], 0)
    for k in ("整合", "新标", "组分", "全句", "语境合", "聚合", "联习", "大均", "通读", "共识"):
        try:
            P[k] = neural(P, k)
        except KeyError:
            pass
    return P


def llm_score(W, name):
    if name.endswith("分工"):
        from .分工 import probs

        return probs(W[name])[0]
    if name.endswith("拆解"):
        from .拆问 import verify

        return verify(W[name])[0]
    if name.endswith(("选择", "评分", "执行", "选择示例")):
        return indirect(W[name])
    return lift(W[name])


def evidence(W):
    return {name: llm_score(W, name) for name in W}


def combine(P, W, L, side, texts, spec):
    # 设置只控制用了哪些分支及其权重。预测从不按题号换模型。
    raw = spec["底座"]
    if raw.startswith("直接:"):
        val = lift(W[raw.split(":")[1]])
        return val.astype(bool), val
    p = P[raw].astype(float)
    t = spec.get("门槛", 0.4)
    addition = spec.get("意见", {})
    if addition:
        assert sum(addition.values()) <= 1.0
        p = (1.0 - sum(addition.values())) * p + sum(w * L[k] for k, w in addition.items())
        if "逐项" in spec:
            from .拆问 import verify

            prob, mask = verify(W[spec["逐项"]])
            p = p + mask * (prob - p) * 0.32
    if "分类" in spec:
        from .分工 import revise

        p = revise(p, W[spec["分类"]], spec.get("权重", 0.5))
    way = spec.get("条件", "直判")
    ans = repeat(p, side.get(spec.get("副项", "3-清-50")), way, t)
    check = spec.get("复查")
    if check in ("支持", "双查"):
        ans = a3check(ans, P["A3"].astype(bool), p)
    if check in ("原规则", "双查"):
        ans = inherited(texts, ans, P["A3"].astype(bool))
    assert ans.any(1).all()
    return ans, p


def build(spec, **args):
    return {**spec, **args}


def emit(P, W):
    """少量有明确目的的消融。各组都保留单用的成绩。"""
    for name in P:
        if name.startswith(
            (
                "中文-",
                "合读-",
                "择",
                "上下文",
                "小鹰",
                "三路",
                "A3",
                "关键词",
                "整合",
                "新标",
                "全句",
                "语境合",
                "组分",
                "专题",
                "描述",
                "融合",
                "聚合",
                "联习",
                "叠",
                "深",
                "大均",
                "通读",
                "共识",
            )
        ):
            t = 0.35 if name.startswith("三路") else 0.4
            yield name, dict(底座=name, 门槛=t)
    for name in ("三路", "小鹰两标", "合读-清-协同", "整合", "新标", "上下文", "全句"):
        if name not in P:
            continue
        t = 0.35 if name == "三路" else 0.40
        spec = dict(底座=name, 门槛=t)
        yield name + "-原规则", build(spec, 复查="原规则")
        yield name + "-支持", build(spec, 复查="支持")
        yield name + "-纠偏", build(spec, 条件="纠偏")
        yield name + "-增补", build(spec, 条件="增补", 复查="原规则")
    for nm in W:
        if nm.endswith("分工"):
            for engine in ("整合", "新标"):
                if engine in P:
                    yield engine + "-" + nm, dict(底座=engine, 分类=nm)
            continue
        yield "直用" + nm, {"底座": "直接:" + nm}
    for size in ("4", "9", "G"):
        straight = size + "直出示例"
        choice = size + "选择"
        guided = size + "专项生成"
        moves = size + "执行"
        sampled = size + "选择示例"
        target = size + "专项评分"
        if straight not in W or choice not in W:
            continue
        patterns = [
            ("辅判", {straight: 0.23, choice: 0.15}),
            ("平衡", {straight: 0.35, choice: 0.20}),
            ("分工", {guided: 0.22, choice: 0.25, sampled: 0.12}),
            ("直译", {guided: 0.34, choice: 0.20}),
            ("互审", {guided: 0.20, straight: 0.18, choice: 0.16}),
            ("执行", {guided: 0.2, moves: 0.24, choice: 0.14}),
            ("近邻", {guided: 0.2, choice: 0.17, size + "邻短评分": 0.16}),
            ("两票", {guided: 0.33, target: 0.17}),
            ("数字", {size + "示例码": 0.24, straight: 0.17, choice: 0.16}),
            ("词码", {size + "示例码": 0.18, guided: 0.18, choice: 0.19}),
        ]
        for n, d in patterns:
            if any(k not in W for k in d):
                continue
            for engine in [
                "三路",
                "小鹰两标",
                "中文-补-全",
                "中文-清-全",
                "整合",
                "新标",
                "上下文",
                "全句",
                "组分",
                "聚合",
                "联习",
                "通读",
                "共识",
            ]:
                if engine not in P:
                    continue
                a = dict(底座=engine, 意见=d)
                key = engine + "-" + size + "-" + n
                yield key, a
                yield key + "查", build(a, 条件="纠偏")
                if engine in ("整合", "新标", "全句", "小鹰两标", "聚合", "联习"):
                    yield key + "保", build(a, 复查="双查")
                    if size + "分工" in W and n in ("互审", "执行"):
                        yield key + "核", build(a, 分类=size + "分工", 权重=0.38)
                    if size + "拆解" in W and n in ("平衡", "分工", "执行"):
                        yield key + "验", build(a, 逐项=size + "拆解", 复查="原规则")
    if {"9专项生成", "4专项生成", "4选择", "9选择"} <= set(W):
        for engine in ["三路", "整合", "新标", "上下文", "全句", "组分", "聚合", "联习", "通读", "共识"]:
            if engine not in P:
                continue
            for tag, d in [
                ("两台", {"9专项生成": 0.23, "4专项生成": 0.12, "9选择": 0.15, "4选择": 0.10}),
                (
                    "多证",
                    {
                        "9专项生成": 0.16,
                        "4专项生成": 0.12,
                        "9执行": 0.12,
                        "4选择": 0.13,
                        "9直出示例": 0.1,
                    },
                ),
            ]:
                if not set(d) <= set(W):
                    continue
                a = dict(底座=engine, 意见=d)
                key = engine + "-" + tag
                yield key, a
                yield key + "保", build(a, 复查="双查")


def inspectdev(include=None):
    P = collect()
    if (WORK / "向量/小鹰+-0-lse-审.npz").exists():
        P["小鹰再审"] = heads("小鹰+-0-lse-审", -1)
    for f in sorted((WORK / "择答").glob("*.npz")):
        z = np.load(f)
        for i in (1, 3, 6):
            P["择" + f.stem + str(i)] = z[f"heat{i}"]
    for kind in ("鹰", "千问"):
        for t in ("0", "1", "2", "02"):
            suffix = "joint" if t == "02" else "lse"
            path = WORK / f"向量/{kind}-{t}-{suffix}-审.npz"
            if path.exists():
                P["深" + kind + t] = np.load(path)["p"].mean(0)
    for name in ("叠0.10", "叠0.25"):
        path = WORK / f"迁移/小鹰+开发_{name}.npz"
        if path.exists():
            P[name] = np.load(path)["p"].mean(0)
    for key in ["语境4", "语境9"]:
        h = []
        for m in ("0", "1", "2"):
            path = WORK / f"向量/{key}-{m}-lse-审.npz"
            if path.exists():
                head = heads(path.stem, -1)
                P["上下文" + key[-1] + m] = head
                if m != "0":
                    h.append(head)
        if key == "语境4" and len(h) == 2:
            P["上下文"] = np.mean(h, 0)
    W = dev_results(
        [
            size + k
            for size in ("4", "9", "G")
            for k in (
                "直出",
                "选择",
                "直出示例",
                "选择示例",
                "专项评分",
                "专项生成",
                "邻短评分",
                "邻短生成",
                "执行",
                "拆解",
                "分工",
                "仅目录",
                "目录码",
                "示例码",
                "目录词",
            )
        ]
    )
    L = evidence(W)
    side = {k: conditional(k) for k in ("3-清-50", "1-清-50")}
    return add_derived(P), W, L, side, txt(dev())


def cost(spec):
    base = spec["底座"]
    dep = int("条件" in spec) + int("复查" in spec)
    return (
        dep
        + len(spec.get("意见", {})) * 2
        + int("逐项" in spec) * 2
        + int("分类" in spec) * 2
        + {
            "整合": 4,
            "聚合": 4,
            "联习": 6,
            "通读": 4,
            "共识": 6,
            "全句": 3,
            "小鹰两标": 2,
            "组分": 5,
            "三路": 3,
            "上下文": 2,
            "新标": 2,
            "语境合": 5,
        }.get(base, 1)
    )


def study():
    args = inspectdev()
    plans = dict(emit(*args[:2]))
    predictions = {k: combine(*args, v)[0] for k, v in plans.items()}
    paths = WORK / "进阶联判.json"
    summary = tab(predictions, {k: cost(v) for k, v in plans.items()})
    summary.update(设置=plans)
    dump(paths, summary)
    show(summary, 10)
    print(
        "范围", len(plans), "设置", len(set(x.tobytes() for x in predictions.values())), "种不同逐题结果"
    )


if __name__ == "__main__":
    study()
