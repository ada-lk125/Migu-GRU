"""基于训练折外分歧和同类问法抽出的人工复核。只按已校验训练底稿的行号索引，交付记录附原始 ID。"""

from collections import Counter
from .共用 import DATA, OUT, LAB, full, base, ids, code, js, dump, read, jl, sha
from GRU.训练 import validate

REFORM = [
    ((2,), [4555, 4197, 3557], "明确只要时间或赛程。否定‘比赛结果’或要看赛程表，不查比分或视频。"),
    ((36,), [7489], "问计分制度，查规则。"),
    ((51,), [4504, 7448, 7712], "几号指球衣号码。"),
    ((50, 51), [5093], "同时问场上位置和球衣号。"),
    ((2, 30), [2301, 2598, 4372, 9218, 9480], "同问何时和从哪看或有无转播。"),
    ((2, 59), [2549], "同时查赛程和看点。"),
    ((2, 8), [3360], "先找下场再查场地。"),
    ((10,), [1959], "问历届榜单，不查比赛时间。"),
    ((29,), [8558, 9019], "球员个人集锦，无具体动作，沿用同类的运动员视频。"),
    ((5, 30), [8434, 9478], "按指定攻防动作筛选视频。"),
    (
        (2, 3),
        [5859, 5866, 6668, 7010, 7668, 7990],
        "以赛事、轮次、时间段或以往交手筛出比赛，再取各场比分。",
    ),
    (
        (),
        [3601, 3911, 4073, 4344, 4569, 4917, 5382, 5424, 6310, 7778, 8038, 9214, 9487],
        "预测、指代或转写不清，或超出体育比赛与运动员资料的查询范围。本次不采用。",
    ),
]
BOUNDARY = [
    (
        (2, 3),
        [
            25,
            193,
            581,
            890,
            923,
            1468,
            2004,
            3460,
            4123,
            4125,
            4126,
            4224,
            4341,
            4443,
            4477,
            4510,
            4513,
            4724,
            4926,
            5024,
            5347,
            5377,
            5384,
            5398,
            5693,
            5895,
            5963,
            6136,
            6258,
            6266,
            6267,
            6272,
            6370,
            6380,
            6382,
            6459,
            6623,
            6662,
            6727,
            6729,
            6776,
            6795,
            6925,
            7078,
            7100,
            7638,
            7836,
            7856,
            7872,
            7964,
            8225,
            9906,
            9907,
            9942,
        ],
        "只点一方和日期，未给对手。本次假设要先按参赛方和日期定位场次，再查比分。若上游允许按球队和日期直接取比分，这条假设须改。",
    ),
]


def main():
    assert (
        sha(DATA / "进阶训练集.jsonl")
        == "6c39a5619b2fff6f0f5b1221cd159392108a99b7947b43ec363afd69d915c80b"
    )
    all_ = full()
    audit = []
    summary = {}
    for spec, ver in [(REFORM, "校"), (BOUNDARY, "清")]:
        group = "明确修正与隔离" if ver == "校" else "单方日期假设"
        for new, ind, why in spec:
            for i in ind:
                q = all_[i]
                assert q and ids(q) != new
                if group == "单方日期假设":
                    assert ids(q) == (3,)
                r = "\n".join(LAB[j] for j in new) if new else None
                audit.append(
                    dict(
                        id=q["id"],
                        input=q["input"],
                        原标签=q["target"],
                        新标签=r,
                        操作="修订" if r else "隔离",
                        原因=why,
                        类别=group,
                    )
                )
                all_[i] = dict(q, target=r) if r else None
        rows = [q for q in all_ if q]
        validate(rows)
        file = DATA / ("复核训练集.jsonl" if ver == "清" else "小修训练集.jsonl")
        jl(file, rows)
        summary[ver] = dict(
            训练数=len(rows),
            单项=sum(len(ids(q)) == 1 for q in rows),
            赛程比分=sum(ids(q) == (2, 3) for q in rows),
            本阶段=dict(Counter(r["操作"] for r in audit if r["类别"] == group)),
            sha256=sha(file),
        )
    assert len(audit) == len({q["id"] for q in audit})
    jl(OUT / "标签复核.jsonl", audit)
    dump(OUT / "标注口径.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
