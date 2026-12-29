"""默认重新编码并推理 500 题。--复算 仅用存档预测检查成绩。"""
import argparse
import json
import tempfile
from pathlib import Path

from 模型.公共 import DATA, RESULT, LABELS, checked, read


def check(rows, questions):
    if len(rows) != 500 or [r["id"] for r in rows] != [q["id"] for q in questions]:
        raise ValueError("题量或题号不匹配")


def score(qs, predictions=None):
    archive = read(RESULT / "逐题结果.jsonl")
    answers = read(DATA / "参考答案.jsonl")
    check(archive, qs)
    check(answers, qs)
    if predictions is not None:
        check(predictions, qs)
    single = multi = miss = extra = 0
    changed = []
    for i, (q, ref, old) in enumerate(zip(qs, answers, archive)):
        if old["input"] != q["input"] or old["target"] != ref["target"]:
            raise ValueError(f"存档原话或参考路径不一致 {q['id']}")
        saved = old["outputs"]["双读复查"]
        current = saved if predictions is None else predictions[i]["paths"]
        gold, pred = set(ref["target"].splitlines()), set(current)
        if not gold or not pred or not (gold | pred) <= set(LABELS) or len(pred) != len(current):
            raise ValueError(f"路径异常 {q['id']}")
        if current != saved:
            changed.append(q["id"])
        if len(gold) == 1:
            single += pred == gold
            extra += len(pred) > 1
        else:
            multi += pred == gold
            miss += bool(gold - pred)
    n = sum(len(r["target"].splitlines()) == 1 for r in answers)
    print(f"整题 {single+multi}/500，单项 {single}/{n}，多项 {multi}/{500-n}，多项漏 {miss}，单项多选 {extra}")
    if changed:
        raise ValueError(f"与原预测不同的题号 {changed}")
    metrics = (single + multi, single, multi, miss, extra)
    record = json.loads(checked(RESULT / "实验记录.json").read_bytes())["历史成绩"]["双读复查"]
    if metrics != tuple(record[k] for k in ("ok", "singleok", "multiok", "miss", "extra")):
        raise ValueError("统计与存档不符")
    if predictions is not None:
        print("500 题逐条路径一致")


def verify_book():
    from openpyxl import load_workbook
    from contextlib import closing

    rows = read(RESULT / "逐题结果.jsonl")
    with closing(load_workbook(checked(RESULT / "500题结果.xlsx"), read_only=True)) as book:
        sheet = iter(book["500题"].values)
        methods = next(sheet)[4:]
        for cells, r in zip(sheet, rows, strict=True):
            outputs = tuple("\n".join(r["outputs"][k]) for k in methods)
            if cells[:3] != (r["id"], r["input"], r["target"]) or cells[4:] != outputs:
                raise ValueError("Excel 逐题记录不一致 " + r["id"])
        print(f"Excel 与逐题记录一致，{len(methods)} 列预测")


def main(recount=False):
    qs = read(DATA / "测试题.jsonl")
    if len({q["id"] for q in qs}) != 500 or any(set(q) != {"id", "input"} for q in qs):
        raise ValueError("题目必须只含题号和原话，且编号唯一")
    if recount:
        print("复算存档，不加载模型")
        score(qs)
        return verify_book()
    from 预测 import make, torch
    torch.set_num_threads(2)
    net = make("双读复查")
    with tempfile.TemporaryDirectory() as tmp:
        # 先完整写入本次输出，再读取存档和参考答案。
        out = Path(tmp) / "预测.jsonl"
        results = net([q["input"] for q in qs])
        with out.open("x", encoding="utf-8") as f:
            for q, paths in zip(qs, results, strict=True):
                print(json.dumps(dict(id=q["id"], paths=paths), ensure_ascii=False), file=f)
        score(qs, [json.loads(line) for line in out.read_bytes().splitlines()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--复算", action="store_true")
    main(ap.parse_args().复算)
