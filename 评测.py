"""python 评测.py。仅使用正式封存题，四路预测落盘、锁定后才读答案。"""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "数据"
OUT = ROOT / "结果/正式500"
MODELS = ("关键词", "A3", "轻量", "候选")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verified(path, digest):
    blob = path.read_bytes()
    if sha(blob) != digest:
        raise ValueError(f"{path.name} 校验失败")
    return blob


def prepare():
    raw = (ROOT / "SHA256.json").read_bytes()
    manifest = json.loads(raw)
    required = {"预测.py", "评测.py", "数据封存.py", "GRU/目录.json"}
    if not isinstance(manifest, dict) or not required <= manifest.keys():
        raise ValueError("项目校验清单不完整")
    for name, digest in manifest.items():
        path = ROOT / name
        if Path(name).is_absolute() or path.resolve() != path or path.name == "测试答案.jsonl":
            raise ValueError("项目清单须使用项目内相对路径，不能包含测试答案")
        verified(path, digest)

    from 数据封存 import INDEX_SHA, QUOTA, SEED, fingerprint, parse

    sealed = (DATA / "封存.json").read_bytes()
    lock = json.loads(sealed)
    hashes = lock["sha256"]
    if lock["seed"] != SEED or lock["配额"] != QUOTA or hashes["排重.json.gz"] != INDEX_SHA:
        raise ValueError("封存设置异常")
    old = set(json.loads(gzip.decompress(verified(DATA / "排重.json.gz", INDEX_SHA))))
    for part in ("训练", "开发"):
        name = f"{part}集.jsonl"
        records = parse(verified(DATA / name, hashes[name]))
        if len(records) != lock[part + "数"]:
            raise ValueError(f"{part}数不符")
        old.update(fingerprint(r["input"]) for r in records)
    qs = parse(verified(DATA / "测试题.jsonl", hashes["测试题.jsonl"]))
    if Counter(q["类型"] for q in qs) != QUOTA:
        raise ValueError("测试题须有日常 400 题、五类专项各 20 题")
    fields = {"id", "input", "group", "类型", "source", "分层"}
    for i, q in enumerate(qs, 1):
        if (
            set(q) != fields
            or q["id"] != f"T{i:03d}"
            or not all(q.values())
            or q["分层"] != ("随机" if q["类型"] == "日常" else "专项")
        ):
            raise ValueError(f"第 {i} 题格式错误")
    fps = {fingerprint(q["input"]) for q in qs}
    if (
        fps & old
        or len(fps) != 500
        or any(len({q[k] for q in qs}) != 500 for k in ("group", "source"))
    ):
        raise ValueError("题面、来源或组存在交叉")
    paths = json.loads((ROOT / "GRU/目录.json").read_bytes())
    if len(set(paths)) != len(paths) or len(paths) != 80:
        raise ValueError("路径目录异常")
    return qs, paths, hashes["测试答案.jsonl"], {"SHA256.json": sha(raw), "封存.json": sha(sealed)}


def predict(qs, paths, audit):
    import torch
    from 预测 import make

    torch.set_num_threads(1)
    rows = [dict(id=q["id"]) for q in qs]
    for name in MODELS:
        results = make(name)([q["input"] for q in qs])
        if len(results) != len(qs):
            raise ValueError(f"{name} 预测条数有误")
        for row, labels in zip(rows, results):
            if (
                not isinstance(labels, list)
                or len(set(labels)) != len(labels)
                or not set(labels) <= set(paths)
            ):
                raise ValueError(f"{name} {row['id']} 输出格式错误")
            row[name] = labels
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    OUT.mkdir(parents=True, exist_ok=False)
    with (OUT / "预测.jsonl").open("xb") as f:
        f.write(payload)
    audit["预测.jsonl"] = sha(payload)
    with (OUT / "预测锁定.json").open("x", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    verified(OUT / "预测.jsonl", audit["预测.jsonl"])
    return rows


def answers(qs, paths, digest):
    from 数据封存 import parse

    rows = parse(verified(DATA / "测试答案.jsonl", digest))
    if [r["id"] for r in rows] != [q["id"] for q in qs]:
        raise ValueError("答案题号或顺序不符")
    gold = []
    for r in rows:
        labels = r["target"].splitlines()
        if (
            set(r) != {"id", "target"}
            or not labels
            or len(set(labels)) != len(labels)
            or not set(labels) <= set(paths)
        ):
            raise ValueError(f"{r['id']} 答案异常")
        gold.append(labels)
    return gold


def paired(delta, strata):
    # 各主类内部按题有放回抽样。改错、不变、改对的计数服从多项分布。
    rng = np.random.default_rng(42)
    draws = np.zeros(10000)
    for kind in sorted(set(strata)):
        d = delta[strata == kind]
        p = np.bincount(d + 1, minlength=3) / len(d)
        loss, _, win = rng.multinomial(len(d), p, len(draws)).T
        draws += win - loss
    return np.quantile(draws / len(delta), [0.025, 0.975]).tolist()


def summary(qs, gold, rows, paths):
    def mask(labels):
        return np.array([[p in items for p in paths] for items in labels])

    y = mask(gold)
    pred = {name: mask([r[name] for r in rows]) for name in MODELS}
    correct = {name: (p == y).all(1) for name, p in pred.items()}
    kinds = np.array([q["类型"] for q in qs])
    slices = {"全部": np.ones(len(y), bool), "随机": kinds == "日常", "专项": kinds != "日常"}
    slices.update({k: kinds == k for k in sorted(set(kinds) - {"日常"})})
    for label, ix in slices.items():
        t = y[ix]
        multi = t.sum(1) > 1
        for name in MODELS:
            p = pred[name][ix]
            hit = correct[name][ix]
            d = hit.astype(int) - correct["A3"][ix]
            tp = (p & t).sum(0)
            n = p.sum(0) + t.sum(0)
            yield [
                label,
                name,
                len(t),
                int(hit.sum()),
                float(hit.mean()),
                float(2 * tp.sum() / n.sum()),
                float((2 * tp[n > 0] / n[n > 0]).mean()),
                int((d > 0).sum()),
                int((d < 0).sum()),
                float(d.mean()),
                *paired(d, kinds[ix]),
                int(multi.sum()),
                int((multi & (t & ~p).any(1)).sum()),
                int((~multi).sum()),
                int((~multi & (p.sum(1) > 1)).sum()),
                int((t & ~p).sum()),
                int((p & ~t).sum()),
            ]


def sheet(book, name, title, headers, widths, rows):
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    if len(rows) > 10:
        ws.freeze_panes = "D6"
    ws.column_dimensions["A"].width = 2
    ws["B2"], ws["B3"] = title, name
    ws["B2"].font = Font(name="Helvetica Neue", size=14, bold=True, color="233B50")
    ws["B3"].font = Font(name="Helvetica Neue", size=10, color="336B87")
    ws.row_dimensions[2].height = 22
    for j, width in enumerate(widths, 2):
        ws.column_dimensions[get_column_letter(j)].width = width
        ws.cell(2, j).border = Border(bottom=Side(style="thin", color="336B87"))
    for i, values in enumerate([headers, *rows], 5):
        for j, value in enumerate(values, 2):
            c = ws.cell(i, j, value)
            if isinstance(value, str):
                c.data_type = "s"  # 原话即使以等号开头也只保存文本。
            if isinstance(value, float):
                c.number_format = "0.00%"
            accent = value in ("改错", "错误")
            c.font = Font(
                name="Helvetica Neue",
                size=10,
                bold=i == 5 or accent,
                color="A33622" if accent else "233B50",
            )
            c.alignment = Alignment(
                vertical="center", wrap_text=True, horizontal="center" if i == 5 else None
            )
            if i == 5 or i % 2 == 0:
                c.fill = PatternFill("solid", fgColor="DDEBF3" if i == 5 else "F3F7FA")
    ws.row_dimensions[5].height = 32
    ws.page_margins.left = ws.page_margins.right = 0.25
    ws.page_margins.top = ws.page_margins.bottom = 0.25
    ws.auto_filter.ref = f"B5:{get_column_letter(len(headers) + 1)}{ws.max_row}"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation, ws.page_setup.fitToHeight = "landscape", 0
    ws.print_title_rows = "1:5"


def report(qs, gold, rows, paths):
    book = Workbook()
    book.remove(book.active)
    sheet(
        book,
        "汇总",
        "正式评测 500 题    整题准确率与相对 A3 的配对差值",
        "分层 模型 题数 全对 整题准确率 Micro-F1 Macro-F1 改对 改错 准确率差 95%下限 95%上限 多项数 多项漏选 单项数 单项多选 漏选路径数 多选路径数".split(),
        [16, 12, 10, 10, 15, 14, 14, 10, 10, 14, 14, 14, 12, 13, 12, 13, 14, 14],
        list(summary(qs, gold, rows, paths)),
    )
    details, changes = [], []
    for q, truth, r in zip(qs, gold, rows):
        t = set(truth)
        base = set(r["A3"]) == t
        line = [q["id"], q["分层"], q["类型"], q["input"], "\n".join(truth)]
        for name in MODELS:
            p = set(r[name])
            actual = "\n".join(r[name]) or "（空）"
            line.extend([actual, "正确" if p == t else "错误"])
            if p != t or not base:
                change = "改对" if p == t else ("改错" if base else "同错")
                changes.append(
                    [
                        q["id"],
                        name,
                        change,
                        q["类型"],
                        q["input"],
                        line[4],
                        "\n".join(r["A3"]),
                        actual,
                        "\n".join(x for x in truth if x not in p),
                        "\n".join(x for x in r[name] if x not in t),
                    ]
                )
        details.append(line)
    sheet(
        book,
        "逐题",
        "逐题参考答案及四路输出",
        ["题号", "分层", "类型", "原话", "参考"]
        + [m + s for m in MODELS for s in ("输出", "判定")],
        [12, 11, 15, 46, 38] + [38, 14] * 4,
        details,
    )
    sheet(
        book,
        "错题与变化",
        "相对 A3 改对、改错和同错的题号及具体路径",
        ["题号", "模型", "对比 A3", "类型", "原话", "参考", "A3 输出", "实际输出", "漏选", "多选"],
        [12, 12, 14, 15, 46, 38, 38, 38, 38, 38],
        changes,
    )
    sheet(
        book,
        "口径",
        "评分口径",
        ["指标", "定义"],
        [22, 96],
        [
            ["整题准确率", "预测路径集合与参考完全一致的题数占比。随机与专项按原配额汇总。"],
            ["Micro-F1", "先汇总命中的路径数，再乘 2 并除以参考和预测路径总数之和。"],
            ["Macro-F1", "对该分层中参考或预测出现过的路径逐条计算 F1，再等权平均。"],
            ["多项漏选", "参考有多条路径，预测漏掉其中至少一条的题数。"],
            ["单项多选", "参考只有一条路径，预测包含两条及以上的题数。"],
            [
                "配对区间",
                "模型整题准确率减 A3。各主类按题配对重抽 10,000 次，取 2.5% 和 97.5% 分位数，种子 42。",
            ],
        ],
    )
    with (OUT / "逐题.xlsx").open("xb") as f:
        book.save(f)


def main():
    if OUT.exists():
        raise FileExistsError("正式结果已存在，拒绝覆盖")
    qs, paths, digest, audit = prepare()
    rows = predict(qs, paths, audit)
    gold = answers(qs, paths, digest)
    report(qs, gold, rows, paths)
    print(OUT / "逐题.xlsx")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"正式评测停止，{exc}")
