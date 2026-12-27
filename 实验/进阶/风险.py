"""在预抽的训练题子集上做内部检查。基准全由其他折训练，只有固定标签示例，禁用全量检索和已看过本折的打分器。"""

import time
import numpy as np
from .共用 import WORK, OUT, js, dump, y, ids, metrics, decode, sets, diff, read, dev, txt
from .判读 import llmrun
from .问法 import answer, short_examples
from .比较 import indirect, lift


def build():
    from .盲区 import draw

    qs = draw()
    assert [q["id"] for q in qs] == js(OUT / "训练内风险样本.json")["ids"]
    assert not set(q["id"] for q in qs) & set(q["id"] for q in short_examples())
    dump(WORK / "风险输入.json", [dict(id=r["id"], input=r["input"]) for r in qs])


def run(m, size, modes=("专项生成", "直出示例", "选择")):
    cases = js(WORK / "风险输入.json")
    bags = js(WORK / "训练内候选.json")
    assert len(cases) == len(bags) == 160
    for mode in modes:
        path = WORK / (str(size) + "内" + mode + ".json")
        if path.exists():
            assert [r["id"] for r in js(path)["记录"]] == [r["id"] for r in cases]
            continue
        if mode == "专项生成":
            answer(m, cases, path)
        elif mode in ("直出示例", "选择", "选择示例"):
            llmrun(m, cases, "选择" if "选择" in mode else "直出", "示例" in mode, path, False, bags, 2)
        elif mode == "执行":
            from .拆问 import ask

            ask(m, cases, bags, path, mode)
        else:
            raise ValueError(mode)


def report(size):
    from .盲区 import draw, key

    rows = draw()
    keep = [q["id"] for q in rows]
    g = y(rows)
    kinds = np.array(list(map(key, rows)))
    pred = {}
    rx = np.load(WORK / "训练内分数.npz")
    p = rx["p"]
    b = rx["pred"]
    pred["只用条件分类器"] = b
    pred["只用语义分类器"] = decode(p, 0.4)
    h = {}
    for arg in ("直出示例", "选择", "专项生成", "选择示例", "执行"):
        path = WORK / (str(size) + "内" + arg + ".json")
        if path.exists():
            seq = js(path)["记录"]
            assert [r["id"] for r in seq] == keep
            h[arg] = indirect(seq) if arg in ("选择", "执行", "选择示例") else lift(seq)
            pred[arg] = lift(seq).astype(bool)
    if len(h) >= 3:
        pred["联合判别"] = decode(
            0.46 * p + 0.18 * h["直出示例"] + 0.16 * h["选择"] + 0.2 * h["专项生成"], 0.4
        )
        pred["平衡"] = decode(0.45 * p + 0.35 * h["直出示例"] + 0.2 * h["选择"], 0.4)

    def group(a):
        return {
            t: metrics(g[idx], a[idx])
            for t, idx in [("总计", kinds != ""), *((v, kinds == v) for v in sorted(set(kinds)))]
        }

    # 另列修订后答案仍一致的子集，不据此重新挑样。
    latest = {r["id"]: r["target"] for r in read(WORK / "稽核训练集.jsonl")}
    stable = np.array([latest.get(r["id"]) == r["target"] for r in rows])
    result = {
        k: dict(**group(a), **diff(g, a, b, rows), 输出=sets(a), 标签稳定集=metrics(g[stable], a[stable]))
        for k, a in pred.items()
    }
    dump(OUT / (str(size) + "B风险检查.json"), result)
    print("分类器输入为其余两折的语义分类分数。正式方案若还含其他输入，这里只能检验相同合分策略。")
    for k, r in result.items():
        print(
            k, [r[s]["ok"] for s in ["总计", "高频", "其他单项", "多项"]], len(r["改对"]), len(r["改错"])
        )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "prep":
        build()
    else:
        report(sys.argv[1])
