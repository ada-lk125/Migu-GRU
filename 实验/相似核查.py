"""只取题面排重。不读标签或使用预测；命中作风险标记，不能据此调整测试答案。"""

import re, unicodedata, difflib
from collections import defaultdict
from 实验.回归200 import DATA, OUT, read, previous, lines, dump


def norm(t):
    t = "".join(x for x in unicodedata.normalize("NFKC", t).casefold() if x.isalnum())
    t = re.sub("^(好的|请问|给我|帮我|我想看|我要看|麻烦|请帮我|请|查看|查询)+", "", t)
    return re.sub(r"\d+", "0", t)


def profile(t):
    words = re.findall(
        r"全场回放|比赛回放|录像|集锦|绝杀|扑救|犯规|回放|比分|赛果|战果|结果|比赛|第0轮|第0节|第0局|几比几|排名|名次|积分|多高|身高|哪场|比赛时间|什么时候|时间|开赛|开打|开球|进球|联赛|几点|对阵|对手|对战|赛程|近0场|上一场|下一场|今天|昨天|在哪|战绩|效力|得分|谁赢|红牌|黄牌|视频|怎么算|为何|为什么|规则|一共|多少|纪录|记录|技术统计|胜负|直播|阵容|0月0日|0年",
        t,
    )
    return tuple(words)


def audit(qs, train):
    src = defaultdict(list)
    prof = defaultdict(list)

    def ngrams(t):
        return {t[i : i + 2] for i in range(len(t) - 1)}

    for row in train:
        t = norm(row["input"])
        for x in ngrams(t):
            src[x].append((row["id"], t))
        prof[profile(t)].append((row["id"], t))
    found = []
    for q in qs:
        s = norm(q["input"])
        gram = ngrams(s)
        p = profile(s)
        matches = {}
        for gr in gram:
            for idx, t in src.get(gr, ()):
                matches[idx, t] = matches.get((idx, t), 0) + 1
        close = [
            (difflib.SequenceMatcher(None, s, t, autojunk=False).ratio(), idx)
            for (idx, t), n in matches.items()
            if n >= max(1, len(gram) * 0.45) and 0.68 * len(s) <= len(t) <= 1.47 * len(s)
        ]
        near, idx = max(close, default=(0, ""))
        # 只换中间一段实体的保守提示；两个以上意图词且文字前后缀合计至少6字。
        templates = []
        if len(p) >= 2:
            for i, t in prof[p]:
                m = difflib.SequenceMatcher(None, s, t, autojunk=False).get_opcodes()
                dif = [o for o in m if o[0] != "equal"]
                if len(dif) == 1 and dif[0][0] == "replace":
                    _, a, b, c, d = dif[0]
                    if len(s) - b + a >= 6 and max(b - a, d - c) <= 10:
                        templates.append(i)
        found.append(
            dict(
                id=q["id"],
                相似度=round(near, 4),
                原话近似ID=idx if near >= 0.85 else "",
                模板疑似ID=templates[:3],
            )
        )
    return found


if __name__ == "__main__":
    qs = read(DATA / "回归200题目.jsonl")
    counts = {}
    for group, rows in [
        ("现训练", read(DATA / "训练集.jsonl")),
        ("原训练", previous("最终训练集.jsonl")),
        ("开发", read(DATA / "开发集.jsonl")),
    ]:
        m = audit(qs, rows)
        lines(OUT / (group + "近似核查.jsonl"), m)
        counts[group] = [
            sum(bool(q["原话近似ID"]) for q in m),
            sum(bool(q["模板疑似ID"]) for q in m),
            sum(bool(q["原话近似ID"] or q["模板疑似ID"]) for q in m),
        ]
    dump(OUT / "近似统计.json", counts)
    print(counts)
