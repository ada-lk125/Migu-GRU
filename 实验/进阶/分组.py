"""历史仅传入题面和编号，不取答案。额外恢复的记录全部来自已存训练文件。"""

import re, csv, sys, subprocess, json
from collections import Counter, defaultdict
from 实验.回归200 import previous
from .共用 import (
    WORK,
    CACHE,
    ROOT,
    DATA,
    OUT,
    base,
    rawkey,
    fp,
    ids,
    code,
    txt,
    integer,
    jl,
    js,
    dump,
    read,
)

sys.path.append(str(CACHE / "lib"))
from rapidfuzz import fuzz, process


def heldout():
    # 只提取历史题面作为隔离清单
    h = [dict(id=r["组"] + "-" + r["id"], input=r["input"]) for r in previous("共享数据/验证.jsonl")]
    s = subprocess.check_output(
        ["git", "show", "739b1d6:共享数据/GRU深度优化/封存/有限证据题目.jsonl"], cwd=ROOT
    )
    return h + [dict(id=d["id"], input=d["input"]) for d in map(json.loads, s.splitlines())]


PAT = re.compile(
    r"(?:最近|近|前|过去|此前|上|最后|上一|下|第|后|那|这)(?:#|几|多)?(?:轮|届|场|个赛季|天|次|回合|局|球)|常规赛|季后赛|淘汰赛|本赛季|赛季|历史|职业生涯|生涯|近期|目前|今儿|近况|当前|上次|今天|昨日|今晚|明天|昨晚|昨天|战绩|最近|交战|历史交锋|交手|碰面|对阵|对战|对决|交锋|赛程|战况|半场|全场|第一|几比几|多少比多少|结果|赛果|胜负|比分|输赢|谁赢|几场|晋级|球员|球队|队员|名单|排名|排行|积分|总分|场均|进球|助攻|被谁|对手|首发|哪几|所有|分别|数据|技术统计|总共|得分|决赛|场次|几点|开打|开赛|时候|战报|回放|录像|比赛|视频|直播|全集|集锦|扣篮|破门|犯规|绝杀|红牌|黄牌|扑救|冠军|最高|所有|各场|多少|几时|在哪|哪场|如何|了吗|是什么|怎么样|怎样|有没有|有哪些|是哪|怎么|是谁|哪天|赢了|输了|谁进的|进了|怎么看|哪里|vs|[第每]?#[年月日号节场次轮分届局]"
)


def template(t):
    return "|".join(PAT.findall(t))


def canonical(s):
    t = rawkey(s.replace("\\r", "").replace("\\n", ""))
    return (
        t.replace("对阵", "vs")
        .replace("对战", "vs")
        .replace("对决", "vs")
        .replace("近期", "最近")
        .replace("如何", "怎样")
        .replace("怎么样", "怎样")
        .replace("查询", "")
        .replace("查看", "")
        .replace("最近#场", "近#场")
        .replace("昨晚", "昨天")
        .replace("历史交锋", "历史交手")
    )


def overlap(a, b):
    # 相同的关键语段，及只换实体的句式提示。特征不用于训练。
    ks = template(a)
    if not ks:
        return False
    return ks == template(b) and len(ks.replace("|", "")) >= 4 and (ks.count("|") >= 1 or len(ks) >= 5)


def labelcheck():
    a = previous("最终训练集.jsonl")
    b = base()
    h = heldout()
    c = {r["id"]: i for i, r in enumerate(b)}
    ex = {
        r["样本ID"] if "样本ID" in r else list(r.values())[2]
        for r in csv.DictReader((DATA / "隔离.csv").open(encoding="utf-8-sig"))
    }
    assert len(ex) == 7
    old = [r for r in a if r["id"] not in c]
    assert len(old) == 547
    sn = list(map(canonical, txt(h)))
    bk = list(map(canonical, txt(b)))
    ht = defaultdict(list)
    for i, s in enumerate(sn):
        ht[template(s)].append(i)
    out = []
    for i, r in enumerate(old):
        s = canonical(r["input"])
        _, sc, m = process.extractOne(s, sn, scorer=fuzz.ratio)
        _, ts, t = process.extractOne(s, bk, scorer=fuzz.ratio)
        tags = [h[v]["id"] for v in ht[template(s)] if overlap(s, sn[v])]
        reason = next(
            (
                note
                for cond, note in [
                    (r["id"] in ex, "原隔离"),
                    (sc >= 77, "题面近似"),
                    (bool(tags), "题型模板近似"),
                    (ts >= 94, "训练近似"),
                ]
                if cond
            ),
            "复核",
        )
        out.append(
            dict(
                n=i,
                **r,
                prior=code(r),
                status=reason,
                相似度=round(sc, 1),
                近题=h[m]["id"],
                模板=tags[:3],
                近训练=b[t]["id"],
                近训分=round(ts, 1),
            )
        )
    assert len(out) == 547
    jl(WORK / "初查.jsonl", out)
    print("初查", Counter(q["status"] for q in out))
    print("战绩：")
    for q in out:
        if q["prior"] == "2,3" and "战绩" in q["input"]:
            print(q["n"], q["input"], q["status"], q["相似度"], q["模板"])


if __name__ == "__main__":
    labelcheck()
