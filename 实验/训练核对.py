"""只读训练标签，给每条路径列真实入选问法、相邻反例和稀缺情况。"""

from collections import Counter
from 实验.回归200 import LAB, OUT, DATA, read, lines, dump
from 实验.标签描述 import LABELS
from 实验.答案判别 import bags


def main():
    train = read(DATA / "训练集.jsonl")
    codes = [tuple(LAB.index(p) for p in r["target"].splitlines()) for r in train]
    vec = [bags(r["input"]) for r in train]
    count = Counter(codes)
    contrast = {
        2: 3,
        3: 2,
        5: 6,
        6: 5,
        10: 11,
        11: 10,
        12: 6,
        13: 12,
        21: 24,
        24: 21,
        29: 30,
        30: 29,
        36: 5,
        62: 12,
        63: 13,
    }
    notes = {
        2: "问哪天、哪轮、有哪些场次。已说清一场且只查赛果时不用额外查赛程。",
        3: "问实际赛果。若还需先列出一批场次，同时选赛程。单问何时开赛不选比分。",
        5: "问具体动作、判罚发生过程或定位动作画面。动作词只用来指明哪场整场回放时不加。",
        6: "问整场某项数据合计或比例。只提分钟数、比分或某一球，不自动加技术统计。",
        12: "要个人数字时查球员统计。只问球队全场表现要分开判断。",
        21: "问当前归属或当前名单。跨时期经历另查转会记录。",
        24: "问转会、签约与历史去向。仅凭球员名字不加。",
        29: "按运动员找个人集锦或图片。点名运动员也可能只想找一场比赛录像。",
        30: "整场回放直接查视频。按具体动作找赛事片段还需定位比赛事件。",
        36: "解释规则依据。还原某次判罚的实际经过才需要加事件。",
    }

    def item(i):
        r = train[i]
        return dict(id=r["id"], input=r["input"], target=r["target"].splitlines())

    out = []
    for k, l in enumerate(LAB):
        pos = [i for i, c in enumerate(codes) if k in c]
        simple = [i for i in pos if len(codes[i]) == 1]
        compound = [i for i in pos if len(codes[i]) > 1]
        rec = dict(
            编号=k,
            路径=l,
            说明=LABELS[k],
            训练数=len(pos),
            单独=len(simple),
            与其他项合用=len(compound),
            边界=notes.get(
                k,
                "仅按目录解释，训练集无正例，不能确认实际覆盖。"
                if not pos
                else "按原有目录及训练标签，邻近例只作复核线索。",
            ),
        )
        if pos:
            a = (simple or pos)[0]
            rec["正例"] = item(a)
            if compound:
                rec["合用例"] = item(compound[0])
            neg = [
                i for i, c in enumerate(codes) if k not in c and (k not in contrast or contrast[k] in c)
            ]
            if neg:
                b = max(neg, key=lambda i: len(vec[i] & vec[a]) / max(1, len(vec[i] | vec[a])))
                rec["邻近未标例"] = item(b)
        out.append(rec)
    lines(OUT / "路径及训练例.jsonl", out)
    dump(OUT / "组合分布.json", [dict(路径=[LAB[j] for j in c], 条数=n) for c, n in count.most_common()])


if __name__ == "__main__":
    main()
