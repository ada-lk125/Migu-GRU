"""逐条查阅旧训练样本后的恢复清单。序号只对应已固定的旧训练源，不进入推理。"""

from collections import Counter
from .分组 import heldout, canonical, template, labelcheck
from .共用 import OUT, DATA, WORK, LAB, base, code, dev, ids, read, txt, integer, fp, dump, jl, sha
from GRU.训练 import validate

# 输入始终是原训练记录原文。只对能确认边界的样本启用。
KEEP = [
    ((2, 3), [5, 15, 185, 383, 395], "要从比赛结果反查击败、淘汰某队的对手，或同时要对手与胜负。"),
    (
        (2, 3),
        [13, 18, 51, 129, 254, 484],
        "问双方交手历史或一段时间里的输赢，得找到交手场次并读取各场赛果。",
    ),
    (
        (2, 3),
        [19, 85, 212, 264, 295, 325, 349, 409, 446, 481, 499, 532, 284],
        "只给了日期、类别或整项赛事，须列出对应场次再取赛果。",
    ),
    ((2, 3), [161, 492, 503, 497], "以‘上一场’、‘最近’或一个特定赛季定位对阵后，再查比分。"),
    ((2, 3), [14, 464], "同时询问比赛结果和轮次或时间。"),
    (
        (3,),
        [24, 58, 67, 163, 197, 225, 293, 314, 323, 380, 392, 422, 477, 480],
        "问已指定单场或决赛的输赢或比分，无须再列赛程。",
    ),
    ((2,), [50, 76, 134, 159, 255], "只询问对阵、场次或比赛时间。"),
    ((30,), [86, 242, 259, 515, 533], "要看整场或赛事视频，没有要求按动作筛片段。"),
    ((2, 5), [30], "先找出双方近五场，再从每场比赛事件中确定进球时间。"),
    ((40,), [229], "身高由球员资料提供，不是比赛技术统计。"),
]
BLOCK = {
    "同场或近似问法": [
        6,
        27,
        28,
        29,
        39,
        43,
        45,
        46,
        54,
        65,
        69,
        70,
        118,
        122,
        130,
        136,
        138,
        158,
        248,
        262,
        304,
        328,
        332,
        382,
        418,
        459,
        462,
        470,
        490,
        491,
        506,
        518,
        523,
        530,
        537,
    ],
    "今天的战绩可能指一场输赢，也可能指最新胜负数": [115],
    "没说明要逐场结果还是当前汇总战绩": [119, 120, 127, 128],
}


def main():
    labelcheck()
    audit = read(WORK / "初查.jsonl")
    b = base()
    h = heldout()
    add = []
    keep = {ix: (paths, note) for paths, numbers, note in KEEP for ix in numbers}
    assert len(keep) == sum(len(ns) for _, ns, _ in KEEP)
    deny = {ix: note for note, ns in BLOCK.items() for ix in ns}
    assert not (set(keep) & set(deny)) and max(deny) < len(audit)
    assert len(audit) == 547
    for i, q in enumerate(audit):
        assert i == q["n"]
        if i in keep:
            assert q["status"] == "复核", q
            m, note = keep[i]
            k = canonical(q["input"])
            family = template(k) or k
            v = dict(
                id=q["id"],
                input=q["input"],
                target="\n".join(LAB[a] for a in m),
                fold=integer(family) % 3,
            )
            q.update(status="恢复", 原因=note, 本次路径=v["target"], 折=v["fold"])
            add.append(v)
        else:
            if q["status"] == "复核":
                q["status"] = deny.get(i, "未选入")
            note = {
                "题面近似": "题面相似度达到 77%，不参与训练。",
                "题型模板近似": "问法骨干与既有留出题相同，保守剔除。",
                "训练近似": "与已有训练题重复程度较高。",
                "原隔离": "沿用项目的原隔离清单。",
                "未选入": "未入本轮人工确认清单，未给出新增标签。",
            }.get(q["status"], q["status"])
            q.update(原因=note, 本次路径=None)
    all_ = b + add
    assert len(set(fp(z["input"]) for z in all_)) == len(all_)
    assert not set(map(fp, txt(h))) & set(map(fp, txt(add)))
    assert not set(map(fp, txt(dev()))) & set(map(fp, txt(add)))
    assert len({q["id"] for q in all_}) == len(all_)
    validate(all_)
    jl(DATA / "进阶训练集.jsonl", all_)
    jl(OUT / "历史移出样本核对.jsonl", audit)
    war = [q for q in audit if "战绩" in q["input"] and q["prior"] == "2,3"]
    assert len(war) == 21
    summary = dict(
        起点=len(b),
        本轮从旧训练恢复=len(add),
        合计=len(all_),
        当前训练单项=sum(len(ids(z)) == 1 for z in all_),
        恢复组合=dict(Counter(map(code, add))),
        更正旧标=[z["id"] for z in audit if z["本次路径"] and z["target"] != z["本次路径"]],
        来源="739b1d6:最终训练集.jsonl（仅差集），原研究底稿及数据/隔离.csv 优先",
        口径="旧资料缺少统一的会话与场次 ID。核对了题面、可识别的场次和问法族，无法证明不存在跨会话近似。未恢复原样本隔离原因无法从留档逐条倒推。",
        状态=dict(Counter(q["status"] for q in audit)),
        原21条=dict(Counter(q["status"] for q in war)),
        原组合=sum(code(q) == "2,3" for q in b),
        新组合=sum(code(q) == "2,3" for q in all_),
        原组合含战绩=sum(code(q) == "2,3" and "战绩" in q["input"] for q in b),
        新组合含战绩=sum(code(q) == "2,3" and "战绩" in q["input"] for q in all_),
        防重题面条数=len(h),
        训练sha256=sha(DATA / "进阶训练集.jsonl"),
    )
    dump(OUT / "补样.json", summary)
    print({k: v for k, v in summary.items() if k not in ("来源", "口径")})


if __name__ == "__main__":
    main()
