"""把目录译成实际要做的查询。整套选项和逐项核对分开测试。模型只接收原话与可选查询。"""

import time
import numpy as np
from .共用 import WORK, LAB, integer, dev, js, dump, decode, metrics, y
from .问法 import ALIAS, GUIDE, short_examples, example, rank_many, render
from 实验.标签描述 import LABELS

# 对常用路径说清它返回什么，避免把问题给出的条件也查一次。
FIELDS = {
    0: "列出相关的赛事名称",
    1: "核对赛季本身的时间跨度",
    2: "查询赛历、对阵、对手、时间或签表以找出比赛",
    3: "查询已经锁定的比赛的比分或输赢",
    4: "取出场阵容",
    5: "从比赛记录还原场上动作、得分者、时间和经过",
    6: "取这一场双方的统计数据",
    8: "取具体球馆或场地",
    10: "找出榜单或名次",
    11: "查询积分值",
    12: "查运动员个人的数据和次数",
    13: "查队伍累计或平均统计数据",
    14: "专门查是否开始、是否结束或比赛进度",
    19: "查运动员参加哪些赛事、是否参加或参加几届",
    20: "查询运动员有没有出场",
    21: "查球员和现效力球队的关系",
    23: "查伤病和康复日期",
    24: "查交易和转会经历",
    25: "查个人奖项和荣誉",
    26: "查球队奖项和历届冠军",
    29: "找个人影像或个人精彩合集",
    30: "找整场、直播或赛事视频资源",
    36: "解释通用判罚标准、计分和赛制",
    38: "查晋级规则",
    51: "查询球衣号",
    64: "分析攻防战术及其成败原因",
}
BRIEF = {j: FIELDS.get(j, v.split("：", 1)[1]) for j, v in enumerate(LABELS)}
PAIRS = {
    (2, 3): "先从赛历找出所问的场次或对手，再查这些场的比分或胜负",
    (5, 30): "定位场上的具体动作，取出对应画面",
    (2, 30): "查比赛安排，同时找转播或录像",
    (2, 5): "查出是哪一场，还原场上的事件",
    (2, 8): "查询比赛安排和对应场馆",
    (2, 14): "查比赛安排和比赛当前状态",
    (2, 59): "查赛程安排和赛前看点",
    (3, 14): "既查比分也单独确认比赛现在是否结束或打到哪",
    (10, 11): "查名次和积分值",
    (10, 12): "给运动员的个人统计指标排名或找该项最高的选手",
    (5, 64): "还原关键回合的过程并分析具体的攻防布置",
    (12, 62): "查选手个人数据再分析发挥",
    (13, 63): "查球队统计再分析表现",
}


def plain(choice):
    key = tuple(sorted(choice))
    return PAIRS.get(key, "，并".join(BRIEF[i] for i in key))


def script(examples=False):
    s = (
        GUIDE
        + """
注意查一支队的多场结果要先定位各场，已给定双方的特定一场不用查赛程。问一个已确定项目的决赛冠军、终场谁赢只查比分。不要因给了比赛时间或轮次就查赛程。比赛里的时间点归比赛事件。
关于技术统计，先看主体是运动员还是双方球队，再看统计范围是一场还是一个阶段。不要把整场的射门、扑救等次数当成逐球过程。
只要看发生过什么，不索要规则条文，就按真实事件处理。"""
    )
    if examples:
        s += "\n已标注的训练例，仅供理解目录。\n" + "\n".join(map(example, short_examples()))
    return s


def task(t, ex):
    if t == "执行":
        return (
            script(ex)
            + "\n你要选能完成请求且没有多余查询的一套做法。每个选项是一套完整做法。只写一个字母。"
        )
    return (
        script(ex)
        + """
逐项判断一份资料的作用。第一种是用户最终要看的结果，第二种是取得结果前必须单独查的资料，第三种是问题已给的条件、可能相关但并非必查、或无关资料。请求包含哪些动作由语义决定，不能按某个字是否出现决定。注意只评价当前选项，其他必查资料由别的查询负责。按给出的选项只输出一个字母。"""
    )


def seqs(row, options, count=2):
    rng = np.random.default_rng([integer(row["input"]), 9841])
    for i in range(count):
        if i % 2 == 0:
            p = rng.permutation(len(options))
        else:
            p = p[::-1]
        yield p.tolist()


def entries(row, bag, t, cap=6):
    prefix = "用户原话 " + render(row["input"]) + "\n"
    if t == "执行":
        return [(prefix + "选哪一套做法？\n", [plain(a) for a in bag])]
    ix = list(dict.fromkeys(j for opt in bag for j in opt))
    return [
        (
            prefix + f"判断这一项的作用。{ALIAS[j]}（{BRIEF[j]}）\n",
            ["用户最终要的事实或内容", "必须先单独查询的资料", "不用查询"],
        )
        for j in ix[:cap]
    ]


def ask(m, rows, bags, dest, mode="执行", examples=True, batch=3, passes=2):
    assert len(rows) == len(bags)
    sys = task(mode, examples)
    keys = []
    groups = []
    tm = time.monotonic()
    for r, b in zip(rows, bags):
        g = []
        for s, opts in entries(r, b, mode):
            loc = []
            for order in seqs(r, opts, passes):
                loc.append((len(keys), order))
                keys.append(
                    s
                    + "\n".join(chr(65 + i) + ". " + opts[j] for i, j in enumerate(order))
                    + "\n一个字母"
                )
            g.append(loc)
        groups.append(g)
    Z = rank_many(m, sys, keys, batch=batch)
    results = []
    for row, bag, group in zip(rows, bags, groups):
        scores = [[Z[z, np.argsort(order)].tolist() for z, order in g] for g in group]
        orders = [[order for _, order in g] for g in group]
        if mode == "执行":
            idx = int(np.mean(scores[0], 0).argmax())
            out = bag[idx]
            rec = dict(候选=bag, 路径=out, 分数=scores[0], 展示顺序=orders[0])
        else:
            tested = list(dict.fromkeys(j for opt in bag for j in opt))[: len(scores)]
            mean = np.mean(scores, 1)
            prob = weights(mean)
            p = prob[:, 0] + prob[:, 1]
            choices = np.nonzero(p > 0.5)[0].tolist() or [int(p.argmax())]
            rec = dict(
                候选=bag,
                核查=tested,
                路径=sorted(tested[j] for j in choices),
                分数=scores,
                展示顺序=orders,
            )
        results.append(dict(id=row["id"], **rec))
    dump(dest, dict(系统提示=sys, 方式=mode, 秒=round(time.monotonic() - tm, 1), 记录=results))
    return results


def weights(z, t=1.5):
    z = np.array(z)
    w = np.exp((z - z.max(-1, keepdims=True)) / t)
    return w / w.sum(-1, keepdims=True)


def verify(items, t=1.5):
    prob = np.zeros((len(items), len(LAB)))
    mask = np.zeros_like(prob)
    for i, row in enumerate(items):
        z = np.mean(row["分数"], 1)
        v = weights(z, t)
        prob[i, row["核查"]] = 1 - v[:, -1]
        mask[i, row["核查"]] = 1
    return prob, mask


def fromdev(m, size, flags=("执行", "拆解"), batch=3, internal=False):
    if internal:
        from .盲区 import draw

        qs = draw()
    else:
        qs = dev()
    inputs = [dict(id=r["id"], input=r["input"]) for r in qs]
    bags = js(WORK / ("训练内候选.json" if internal else "开发候选组.json"))
    for flag in flags:
        dest = WORK / (str(size) + ("内" if internal else "") + flag + ".json")
        ans = ask(m, inputs, bags, dest, flag[:2], "短" not in flag, batch)
        from .判读 import make_labels

        print(dest.stem, metrics(y(qs), make_labels([r["路径"] for r in ans])), flush=True)
