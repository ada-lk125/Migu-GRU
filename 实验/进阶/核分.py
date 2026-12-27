"""核对版本与预测封存，再读取历史答案。一个方法只能对应一份预测。"""

import math, sys
from collections import Counter
from .共用 import OUT, ROOT, DATA, LAB, WORK, DEP, dump, jl, sha, js, read
from 实验.回归200 import verify, checkpaths, lines, dump as once

OLD = ROOT / "结果/回归200"


def rel(p):
    return str(p.relative_to(ROOT))


def document(paths):
    return {rel(p): sha(p) for p in sorted(set(paths))}


def load_plan():
    verify(OUT / "版本锁.json")
    return js(OUT / "选择.json")


def check_inputs():
    # 在预测进程仅读取题面和上次封存文件的摘要清单。
    assert sha(DATA / "回归200题目.jsonl") == js(OLD / "数据锁.json")["数据/回归200题目.jsonl"]
    rows = read(DATA / "回归200题目.jsonl")
    assert all(set(r) == {"id", "input"} and len(r["input"]) > 0 for r in rows)
    assert len(rows) == 200 and {r["id"] for r in rows} == {f"F{i:03d}" for i in range(1, 201)}
    return rows


def results(rows, pred, aux, where):
    # 输入只包括题号和原话。完整预测全部落盘，最后写锁。不能有漏行、多行或未知路径。
    plan = load_plan()
    assert rows == check_inputs()
    names = plan["展示"]
    assert set(names) == set(pred)
    assert all(len(v) == len(rows) for v in pred.values())
    output = []
    for i, q in enumerate(rows):
        output.append(dict(id=q["id"], pred={k: checkpaths(pred[k][i]) for k in names}))
    where.mkdir(exist_ok=True, parents=True)
    lines(where / "封存预测.jsonl", output)
    once(where / "预测锁.json", document([where / "封存预测.jsonl", OUT / "版本锁.json", *aux]))


def count(items, m, ref):
    def score(r, k):
        return r["models"][k]["verdict"] == "全对"

    def totals(arr):
        return [sum(score(r, m) for r in arr), len(arr)]

    def cmp(b):
        gain = [r["id"] for r in items if score(r, m) and not score(r, b)]
        loss = [r["id"] for r in items if not score(r, m) and score(r, b)]
        n = len(gain) + len(loss)
        pv = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(len(gain), len(loss)) + 1)) / (2**n))
        return dict(改对=gain, 改错=loss, 净增=len(gain) - len(loss), 配对p=round(pv, 6))

    info = {"总计": totals(items)}
    for key in list(dict.fromkeys(k for r in items for k in r["flags"])):
        info[key] = totals([r for r in items if key in r["flags"]])
    info["互斥判定"] = Counter(r["models"][m]["verdict"] for r in items)
    info["多项有漏"] = [
        sum(bool(r["models"][m]["miss"]) for r in items if len(r["g"]) > 1),
        info["多项"][1],
    ]
    info["单项多选"] = [
        sum(len(r["models"][m]["pred"]) > 1 for r in items if len(r["g"]) == 1),
        info["单项"][1],
    ]
    info["对A3"] = cmp("A3")
    info["对三路"] = cmp("上轮三路")
    info["对开发首选"] = cmp(ref)
    for attr in ("miss", "extra"):
        info[attr] = Counter(k for r in items for k in r["models"][m][attr])
    return info


def run():
    plan = load_plan()
    verify(OUT / "预测锁.json")
    rows = check_inputs()
    pred = read(OUT / "封存预测.jsonl")
    assert len(pred) == len(rows)
    assert [r["id"] for r in pred] == [q["id"] for q in rows]
    # 如果这个程序开始运行，所有模型已经冻结且交齐答案。
    verify(OLD / "数据锁.json")
    verify(OLD / "预测锁.json")
    g = read(DATA / "回归200答案.jsonl")
    names = plan["展示"]
    old = read(OLD / "逐题结果.jsonl")
    assert len(old) == len(g) == len(rows)
    train = read(DATA / "训练集.jsonl")
    combos = {frozenset(q["target"].splitlines()) for q in train}
    updated = {frozenset(q["target"].splitlines()) for q in read(DATA / "稽核训练集.jsonl")}
    suspect = set()
    for key in ["原训练", "现训练", "开发"]:
        suspect.update(
            r["id"] for r in read(OLD / (key + "近似核查.jsonl")) if r["原话近似ID"] or r["模板疑似ID"]
        )
    cuts = {
        "纯比分": [3],
        "纯赛程": [2],
        "赛程和比分": [2, 3],
        "只查赛事视频": [30],
        "动作视频": [5, 30],
        "只查比赛事件": [5],
        "只查规则": [36],
        "只查个人视频": [29],
        "单场技术统计": [6],
        "球员统计": [12],
        "只查积分": [11],
        "积分与排名": [10, 11],
    }
    items = []
    baseline = {"关键词": "关键词", "A3": "A3", "上轮三路": "候选"}
    for r, t, o, v in zip(rows, g, old, pred):
        assert r["id"] == t["id"] == o["id"] == v["id"] and r["input"] == o["input"]
        G = frozenset(checkpaths(t["g"]))
        assert G == frozenset(o["g"]) and set(v["pred"]) == set(names)
        keys = sorted(map(LAB.index, G))
        flags = ["单项" if len(G) == 1 else "多项"]
        for pool, k in [(combos, "新组合"), (updated, "复核后仍未见组合")]:
            if len(G) > 1 and G <= set().union(*pool) and G not in pool:
                flags.append(k)
        if r["id"] not in suspect:
            flags.append("排除疑似近似")
        flags.extend(k for k, s in cuts.items() if keys == s)
        assert set(o["flags"]) <= set(flags)
        methods = {}
        for name in names:
            p = checkpaths(v["pred"][name])
            s = set(p)
            if name in baseline:
                assert s == set(o["models"][baseline[name]]["pred"]), (r["id"], name)
            miss = G - s
            extra = s - G
            verdict = ("错选" if extra else "漏选") if miss else ("多选" if extra else "全对")
            methods[name] = dict(pred=p, verdict=verdict, miss=sorted(miss), extra=sorted(extra))
        items.append(dict(**r, g=t["g"], flags=flags, models=methods))
    reports = {m: count(items, m, plan["开发首选"]) for m in names}
    assert [reports[k]["总计"][0] for k in baseline] == [128, 139, 149]
    for m, h in reports.items():
        print(
            m,
            *[h[k][0] for k in ("总计", "单项", "多项", "新组合", "多项有漏", "单项多选")],
            len(h["对三路"]["改对"]),
            len(h["对三路"]["改错"]),
        )
    lines(OUT / "逐题结果.jsonl", items)
    once(OUT / "成绩.json", reports)


if __name__ == "__main__":
    run()
