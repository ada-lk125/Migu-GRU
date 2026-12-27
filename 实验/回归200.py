"""python -m 实验.回归200 prepare | lock | predict | score 。保持原 500 题入口不变。"""

from pathlib import Path
import json, subprocess, hashlib, sys, time
from collections import Counter
from 数据封存 import fingerprint as fp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "结果/回归200"
DATA = ROOT / "数据"
LAB = json.loads((ROOT / "GRU/目录.json").read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, data):
    s = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if p.exists():
        if p.read_text() != s:
            raise ValueError(f"拒绝覆盖已有文件 {p}")
    else:
        p.write_text(s)


def lines(p, rows):
    s = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if p.exists():
        assert p.read_text() == s
    else:
        p.write_text(s)


def read(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def previous(name):
    b = subprocess.check_output(["git", "show", "739b1d6:" + name], cwd=ROOT)
    assert (
        hashlib.sha256(b).hexdigest()
        == json.loads((ROOT / "结果/来源.json").read_bytes())["历史文件"][name]
    )
    return [json.loads(s) for s in b.splitlines() if s.strip()]


def checkpaths(ans):
    assert ans and len(ans) == len(set(ans)) and set(ans) <= set(LAB)
    return sorted(ans, key=LAB.index)


def prepare():
    rows = [r for r in previous("共享数据/验证.jsonl") if r["组"] == "11月26日最终200"]
    assert len(rows) == len(set(fp(q["input"]) for q in rows)) == 200
    assert {q["id"] for q in rows} == {f"F{i:03d}" for i in range(1, 201)}
    paths = [
        DATA / "回归200题目.jsonl",
        DATA / "回归200答案.jsonl",
        DATA / "开发集.jsonl",
        DATA / "训练集.jsonl",
        ROOT / "GRU/目录.json",
        OUT / "实验约定.md",
    ]
    lines(paths[0], [dict(id=q["id"], input=q["input"]) for q in rows])
    lines(paths[1], [dict(id=q["id"], g=checkpaths(q["g"])) for q in rows])
    lines(OUT / "历史输出.jsonl", [{k: q[k] for k in ["id", "A3", "F5", "A0"]} for q in rows])
    paths.append(OUT / "历史输出.jsonl")
    for k, v in json.loads((ROOT / "GRU/配置.json").read_bytes())["files"].items():
        assert sha(ROOT / "GRU" / k) == v
    dump(OUT / "数据锁.json", {str(p.relative_to(ROOT)): sha(p) for p in paths})
    orig = previous("最终训练集.jsonl")
    train = read(paths[3])
    dev = read(paths[2])
    from GRU.训练 import validate

    validate(train)

    def labels(q):
        return frozenset(checkpaths(q["target"].splitlines()))

    fset = {fp(q["input"]) for q in rows}
    result = {}
    for group, ls in [("原训练", orig), ("现训练", train), ("开发", dev)]:
        sets = Counter(labels(q) for q in ls)
        counts = Counter(v for q in ls for v in labels(q))
        same = len({fp(q["input"]) for q in ls} & fset)
        result[group] = dict(
            记录=len(ls),
            唯一规范原话=len(set(fp(q["input"]) for q in ls)),
            与200原话相同=same,
            标签组合数=len(sets),
            项目数=Counter(len(labels(q)) for q in ls),
            无正例=sum(not counts[p] for p in LAB),
            各路径={p: counts[p] for p in LAB},
        )
        assert same == 0
    a, b = ({q["id"]: q for q in ls} for ls in (orig, train))
    common = a.keys() & b.keys()
    result["按ID"] = dict(
        共有=len(common),
        仅原训练=len(a) - len(common),
        仅现训练=len(b) - len(common),
        改标=sum(labels(a[i]) != labels(b[i]) for i in common),
    )
    lines(
        OUT / "共有ID改标.jsonl",
        [
            dict(id=i, input=b[i]["input"], 原=a[i]["target"], 现=b[i]["target"])
            for i in sorted(common)
            if labels(a[i]) != labels(b[i])
        ],
    )
    dump(OUT / "数据核对.json", result)
    print(result["按ID"])
    import 预测, torch

    torch.set_num_threads(1)
    for method, key in [("A3", "A3"), ("关键词", "A0")]:
        preds = 预测.make(method)([q["input"] for q in rows])
        assert len(preds) == 200
        print(method, "差异数", sum(set(p) != set(q[key]) for p, q in zip(preds, rows)))
        assert all(set(p) == set(q[key]) for p, q in zip(preds, rows))
        lines(OUT / (method + "复现.jsonl"), [dict(id=q["id"], pred=p) for q, p in zip(rows, preds)])


def verify(file):
    for name, digest in json.loads(file.read_bytes()).items():
        if sha(ROOT / name) != digest:
            raise ValueError("校验不符 " + name)


if __name__ == "__main__" and sys.argv[1] == "prepare":
    prepare()


def lock():
    verify(OUT / "数据锁.json")
    plan = json.loads((OUT / "选择.json").read_bytes())
    from 实验.答案判别 import checkweights

    dump(OUT / "外置模型.json", checkweights())
    files = [
        OUT / "外置模型.json",
        OUT / "数据锁.json",
        OUT / "选择.json",
        OUT / "入围说明.md",
        ROOT / "预测.py",
        ROOT / "数据封存.py",
    ]
    files.extend(OUT.glob("*近似核查.jsonl"))
    for folder in [
        "实验",
        "GRU",
        "关键词",
        "候选",
        "结果/回归200/语义微调",
        "结果/多选",
        "结果/语义新",
        "结果/标签描述",
        "结果/回归200/五路",
        "结果/回归200/六路",
    ]:
        files.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and p.suffix not in (".pyc", ".log", ".tmp", ".mjs")
            and not p.name.startswith(".")
        )
    for tag in ("Qwen", "Gemma", "Gemma示例"):
        path = OUT / (tag + "开发.json")
        if path.exists():
            files.append(path)
    files.extend(
        [
            ROOT / "结果/开发对照.jsonl.gz",
            ROOT / "结果/折外对照.jsonl.gz",
            OUT / "开发特征.npz",
            OUT / "折外特征.npz",
        ]
    )
    dump(OUT / "版本锁.json", {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)})
    print(plan["开发首选"], len(files))


def run_predict():
    verify(OUT / "版本锁.json")
    from 实验.回归方案 import runlight, single
    import torch

    torch.set_num_threads(1)
    plan = json.loads((OUT / "选择.json").read_bytes())
    from 实验.答案判别 import checkweights

    assert checkweights() == json.loads((OUT / "外置模型.json").read_bytes())
    target = OUT / "逐项预测"
    target.mkdir(exist_ok=True)
    qs = read(DATA / "回归200题目.jsonl")
    assert all(set(q) == {"id", "input"} for q in qs)
    assert (
        sha(DATA / "回归200题目.jsonl")
        == json.loads((OUT / "数据锁.json").read_bytes())["数据/回归200题目.jsonl"]
    )
    for name, digest in json.loads((OUT / "数据锁.json").read_bytes()).items():
        if name in ("数据/训练集.jsonl", "数据/开发集.jsonl", "GRU/目录.json"):
            assert sha(ROOT / name) == digest, name
    texts = [q["input"] for q in qs]

    def write(tag, pred):
        assert len(pred) == 200
        lines(
            target / (tag + ".jsonl"), [dict(id=q["id"], pred=checkpaths(p)) for q, p in zip(qs, pred)]
        )

    import gc

    for tag in [
        "关键词",
        "A3",
        "轻量",
        "候选",
        "并行GRU",
        "融合批量",
        "GLiClass",
        "Qwen",
        "Gemma",
        "Gemma示例",
    ]:
        group = (
            [k for k in ("A3", "综合融合", "微调BGE", "路径融合", "Granite") if k in plan["方法"]]
            if tag == "融合批量"
            else [tag]
        )
        if tag != "融合批量" and tag not in plan["方法"]:
            continue
        record = target / (tag + "计时.json")
        if record.exists():
            for k, v in json.loads(record.read_bytes())["摘要"].items():
                assert sha(target / k) == v
            continue
        t = time.perf_counter()
        if tag == "融合批量":
            res = runlight(texts, plan, evidence=True)
            for k in group:
                write(k, res[k])
            del res
        else:
            write(tag, single(tag, texts, plan, evidence=True))
        elapsed = round(time.perf_counter() - t, 3)
        dump(
            record,
            {
                "200题总秒_含加载": elapsed,
                "摘要": {k + ".jsonl": sha(target / (k + ".jsonl")) for k in group},
            },
        )
        print(tag, elapsed, flush=True)
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    files = [target / (k + ".jsonl") for k in plan["方法"]]
    verify(OUT / "版本锁.json")
    files.extend(OUT.glob("*候选.json"))
    files.append(OUT / "路径分数.npz")
    dump(OUT / "预测锁.json", {str(p.relative_to(ROOT)): sha(p) for p in files})


def evaluate():
    verify(OUT / "版本锁.json")
    verify(OUT / "预测锁.json")
    verify(OUT / "数据锁.json")
    plan = json.loads((OUT / "选择.json").read_bytes())
    inputs = read(DATA / "回归200题目.jsonl")
    order = [q["id"] for q in inputs]

    def aligned(file):
        a = read(file)
        assert [r["id"] for r in a] == order
        return a

    pred = {m: [r["pred"] for r in aligned(OUT / "逐项预测" / (m + ".jsonl"))] for m in plan["方法"]}
    assert len(pred) == sum(
        k.endswith(".jsonl") for k in json.loads((OUT / "预测锁.json").read_bytes())
    )
    hist = aligned(OUT / "历史输出.jsonl")
    for k, old in [("A3", "A3"), ("关键词", "A0")]:
        assert all(set(r) == set(h[old]) for r, h in zip(pred[k], hist))
    pred["F5历史"] = [checkpaths(h["F5"]) for h in hist]
    answers = [r["g"] for r in aligned(DATA / "回归200答案.jsonl")]
    train = read(DATA / "训练集.jsonl")
    combos = {frozenset(r["target"].splitlines()) for r in train}
    trainlabels = set().union(*combos)
    suspect = set()
    for k in ["原训练", "现训练", "开发"]:
        suspect.update(
            r["id"] for r in aligned(OUT / (k + "近似核查.jsonl")) if r["原话近似ID"] or r["模板疑似ID"]
        )
    items = []
    for i, (q, answer) in enumerate(zip(inputs, answers)):
        flags = []
        ids = {LAB.index(v) for v in answer}
        for label, s in [
            ("单项", len(ids) == 1),
            ("多项", len(ids) > 1),
            ("新组合", len(ids) > 1 and set(answer) <= trainlabels and frozenset(answer) not in combos),
            ("纯比分", ids == {3}),
            ("纯赛程", ids == {2}),
            ("赛程和比分", ids == {2, 3}),
            ("只查赛事视频", ids == {30}),
            ("动作视频", ids == {5, 30}),
            ("只查比赛事件", ids == {5}),
            ("只查规则", ids == {36}),
            ("排除疑似近似", q["id"] not in suspect),
        ]:
            if s:
                flags.append(label)
        row = dict(**q, g=answer, flags=flags, models={})
        for name, results in pred.items():
            p = results[i]
            extra = set(p) - set(answer)
            miss = set(answer) - set(p)
            verdict = (
                "全对"
                if not extra and not miss
                else "错选"
                if extra and miss
                else "漏选"
                if miss
                else "多选"
            )
            row["models"][name] = dict(pred=p, verdict=verdict, miss=sorted(miss), extra=sorted(extra))
        items.append(row)
    lines(OUT / "逐题结果.jsonl", items)

    def right(r, m):
        return r["models"][m]["verdict"] == "全对"

    def counts(sub, m):
        return [sum(right(r, m) for r in sub), len(sub)]

    def compare(m, ref):
        import math

        gain = [q["id"] for q in items if right(q, m) and not right(q, ref)]
        loss = [q["id"] for q in items if not right(q, m) and right(q, ref)]
        n = len(gain) + len(loss)
        p = min(1, 2 * sum(math.comb(n, i) for i in range(min(len(gain), len(loss)) + 1)) / (2**n))
        return dict(改对=gain, 改错=loss, 净增=len(gain) - len(loss), 配对p=round(p, 5))

    stats = {}
    for m in pred:
        info = {"总计": counts(items, m)}
        for k in [
            "单项",
            "多项",
            "新组合",
            "纯比分",
            "纯赛程",
            "赛程和比分",
            "只查赛事视频",
            "动作视频",
            "只查比赛事件",
            "只查规则",
            "排除疑似近似",
        ]:
            info[k] = counts([r for r in items if k in r["flags"]], m)
        info["互斥判定"] = dict(Counter(r["models"][m]["verdict"] for r in items))
        info["多项有漏"] = [
            sum(bool(q["models"][m]["miss"]) for q in items if len(q["g"]) > 1),
            info["多项"][1],
        ]
        info["单项多选"] = [
            sum(len(q["models"][m]["pred"]) > 1 for q in items if len(q["g"]) == 1),
            info["单项"][1],
        ]
        info["对A3"] = compare(m, "A3")
        info["对F5"] = compare(m, "F5历史")
        for k in ["miss", "extra"]:
            info[k] = dict(Counter(l for q in items for l in q["models"][m][k]))
        stats[m] = info
        print(
            m,
            info["总计"],
            info["单项"],
            info["多项"],
            info["新组合"],
            info["多项有漏"],
            info["单项多选"],
            len(info["对A3"]["改对"]),
            len(info["对A3"]["改错"]),
        )
    assert (
        stats["A3"]["总计"] == [139, 200]
        and stats["关键词"]["总计"] == [128, 200]
        and stats["F5历史"]["总计"] == [140, 200]
    )
    dump(OUT / "成绩.json", stats)
    dump(
        OUT / "互补.json",
        dict(
            至少一版答对=sum(any(right(q, m) for m in pred) for q in items),
            全错=[q["id"] for q in items if not any(right(q, m) for m in pred)],
        ),
    )


if __name__ == "__main__" and sys.argv[1] != "prepare":
    {"lock": lock, "predict": run_predict, "score": evaluate}[sys.argv[1]]()
