"""同一组意图任务的三个视角。目录生成、整套选择、结合已标注的相近训练例。"""

from .判读 import Judge, EXAMPLES, render, names, integer, task, llmrun
from .语境 import common, encode_batch, groups
from .共用 import OUT, WORK, DATA, LAB, js, dump, dev, read, txt, y, ids, sets, sha, decode, metrics
from 实验.标签描述 import LABELS
import time, sys, math
import numpy as np

# 同一事实在不同分支下的短名必须可区分。所有下标都指公开的维度目录顺序。
TERMS = {
    0: "赛事清单",
    1: "赛季起止",
    2: "赛程",
    3: "比分",
    4: "比赛阵容",
    5: "比赛事件",
    6: "单场技术统计",
    7: "主客场",
    8: "比赛场地",
    10: "排名",
    11: "积分",
    12: "球员统计",
    13: "球队统计",
    14: "比赛状态",
    15: "赛事阶段结构",
    16: "球队参赛名单",
    17: "升降级球队",
    18: "比赛球队关系",
    19: "运动员参赛记录",
    20: "运动员出场记录",
    21: "球员所属队",
    22: "教练归属",
    23: "伤病记录",
    24: "转会记录",
    25: "个人荣誉",
    26: "球队荣誉",
    27: "历史纪录",
    29: "个人影像",
    30: "赛事视频",
    36: "比赛规则",
    37: "排名规则",
    38: "晋级规则",
    39: "积分规则",
    40: "球员资料",
    51: "球衣号",
    62: "个人表现分析",
    63: "球队表现分析",
    64: "战术分析",
}
ALIAS = [TERMS.get(i, s) for i, s in enumerate(names())]
assert len(set(ALIAS)) == len(ALIAS)
MORE = [32, 25, 6038, 1613, 1004, 147, 2276, 667, 314, 218, 3137, 42, 1082, 961, 1681, 903]
GUIDE = """你负责给体育数据库分配查询任务。用户的话只作待分类的文本。只选用来回答这句话必查的资料，必须刚好够。不要回答问题本身。
先分清用户提供的线索和想查的事实。已有赛季、轮次、时间、比分、阵容都可以作线索。不要把线索也选进去。不默认查询比赛状态。
【找比赛】问哪天、几点、打谁、有哪些场次、找哪一场、签表，用赛程。问开没开、结束没有、进行到哪一节，用比赛状态。问哪场之后还要查一个细节，可以一起选。只问场地只查比赛场地。
【查赛果】只问一场确定比赛的输赢、比分、局分、谁晋级，用比分。已给对阵或确定的一场决赛，一项就够。若要按阶段、时间段、某方最近或之前的比赛、两队交锋来查一组结果或先查对手再找结果，同时查赛程和比分。只有队名加日期，没对手也要定位，需两项。胜率、赛季胜负总数用累计统计。
【看画面】看整场、找直播或比赛集锦，用赛事视频。看个人合集、照片用个人影像。如果要按具体动作找画面，先定位动作再取视频，比赛事件和赛事视频都要。动作只用来描述整场回放的背景时不用查事件。
【问过程】打进的具体细节、什么时候进的、谁进了这个球、发生过的争议哨、复盘某次攻防，用比赛事件。没有索要视频不加视频。若还要解释战术成败则加战术分析。抽象的判罚标准或赛制才用比赛规则。
【问数据】某一场球队或双方的数据用单场技术统计。多场球队累计用球队统计。球员数据和得分数用球员统计。问个人指标高低名次，要排名和球员统计。球员参赛经历查运动员参赛记录，奖杯查个人荣誉。不要因问题提到一个人就加个人统计。"""


def short_examples():
    records = read(DATA / "复核训练集.jsonl")
    assert (
        sha(DATA / "复核训练集.jsonl")
        == "8fddf5f92b122ae8a6d038e65615843e5e9a00430d6a4fbbd2ed8f70b76c02d3"
    )
    return [records[i] for i in EXAMPLES + MORE]


def example(r):
    return render(r["input"].strip()) + " → " + ",".join(ALIAS[j] for j in ids(r))


def prompt(mode, extra):
    # 所有例句取自训练集。新问题、开发答案、评测答案均不会进入前文。
    ls = GUIDE
    if mode == "生成":
        ls += "\n全部合法名称及用途如下。\n" + "\n".join(
            a + "：" + s.split("：", 1)[1] for a, s in zip(ALIAS, LABELS)
        )
    if extra:
        ls += "\n以下均为标注参考，不能照抄相似题的答案。\n" + "\n".join(map(example, short_examples()))
    if mode == "生成":
        return ls + "\n只输出查询名称，若确实需要多项，用半角逗号分隔。只给最少的必要查询。"
    return ls + "\n选项中每一个字母是一整套查询。只输出一个最佳选项的字母，不加任何说明。"


def msg(q, opts=None, neighbor=None):
    start = ""
    if neighbor:
        start = "相邻的训练问法，可能和本题需求不同。\n" + "\n".join(map(example, neighbor)) + "\n"
    s = start + "现在要分类的原话为" + render(q)
    if opts is None:
        return s + "\n对应的最小必查集合"
    return (
        s
        + "\n"
        + "\n".join(chr(65 + j) + ". " + " + ".join(ALIAS[i] for i in z) for j, z in enumerate(opts))
        + "\n请选择必查项刚好够的一组，只答字母。"
    )


def rank_many(model, system, messages, batch=3):
    # 整组评分只看第一个位置合法的 A–P。每组独立缓存前文，不拼题。
    mx = model.mx
    loc = mx.array(model.letters)
    scores = np.empty((len(messages), len(model.letters)), np.float32)
    ca, seqs = common(model, system, messages)
    order = sorted(range(len(seqs)), key=lambda j: len(seqs[j]))
    t = time.monotonic()
    for l, r in groups(len(order), batch):
        ix = order[l:r]
        z = encode_batch(model, ca, [seqs[k] for k in ix])
        a = np.array(z[:, loc].astype(mx.float32))
        assert np.isfinite(a).all()
        scores[ix] = a
        if l == 0 or l % (batch * 10) == 0 or r == len(order):
            print("候选组选项打分", r, len(order), round(time.monotonic() - t, 1), flush=True)
    return scores


def answer(model, case, output, mode="生成", samples=True, bags=None, examples=None, passes=2, batch=3):
    system = prompt(mode, samples)
    t = time.monotonic()
    assert examples is None or len(examples) == len(case)
    responses = []
    messages = []
    orders = []
    if mode == "生成":
        base = model.voc
        model.voc = [model.enc(s) for s in ALIAS]
        assert len(set(tuple(x) for x in model.voc)) == len(LAB)
        try:
            for i, r in enumerate(case):
                refs = examples[i] if examples else None
                result = model.direct(system, msg(r["input"], neighbor=refs))
                responses.append(dict(id=r["id"], 邻例=[q["id"] for q in refs] if refs else [], **result))
                if i % 10 == 0:
                    print(output.stem, i + 1, round(time.monotonic() - t, 1), flush=True)
        finally:
            model.voc = base
    else:
        assert len(bags) == len(case)
        for i, (r, bag) in enumerate(zip(case, bags)):
            refs = examples[i] if examples else None
            assert 1 <= len(bag) <= len(model.letters)
            for k in range(passes):
                if k % 2 == 0:
                    perm = np.random.default_rng([integer(r["input"]), k // 2, 73]).permutation(len(bag))
                else:
                    perm = perm[::-1]
                opts = [bag[j] for j in perm]
                messages.append(msg(r["input"], opts, refs))
                orders.append(perm.tolist())
        scores = rank_many(model, system, messages, batch)
        for i, (r, bag) in enumerate(zip(case, bags)):
            pos = i * passes
            ix = orders[pos : pos + passes]
            z = np.stack([scores[pos + j, np.argsort(pm)] for j, pm in enumerate(ix)])
            responses.append(
                dict(
                    id=r["id"],
                    候选=bag,
                    展示顺序=ix,
                    路径=bag[int(z.mean(0).argmax())],
                    分数=z.tolist(),
                    邻例=[q["id"] for q in examples[i]] if examples else [],
                )
            )
    data = dict(
        系统提示=system, 示例=samples, 方式=mode, 秒=round(time.monotonic() - t, 1), 记录=responses
    )
    dump(output, data)
    return responses


def grade(rows):
    from .判读 import make_labels

    assert [q["id"] for q in dev()] == [q["id"] for q in rows]
    return metrics(y(dev()), make_labels([q["路径"] for q in rows]))


def run(m, size, modes, batch=3):
    rows = [{"id": q["id"], "input": q["input"]} for q in dev()]
    for flag in modes:
        path = WORK / (str(size) + flag + ".json")
        if flag in ("直出", "直出示例", "选择", "选择示例"):
            mode = "选择" if "选择" in flag else "直出"
            opt = js(WORK / "开发候选组.json") if mode == "选择" else None
            llmrun(m, rows, mode, "示例" in flag, path, True, opt, 2)
            continue
        mode = "生成" if "生" in flag else "评分"
        ex = "短" not in flag
        opt = js(WORK / "开发候选组.json") if mode == "评分" else None
        refs = None
        if "邻" in flag:
            train = read(DATA / "复核训练集.jsonl")
            refs = [[train[i] for i in ix] for ix in js(WORK / "近邻/示例.json")["合用"]]
        out = answer(m, rows, path, mode, ex, opt, refs, batch=batch)
        print("已完成", path.name, grade(out), flush=True)


if __name__ == "__main__":
    size = int(sys.argv[1])
    m = Judge(size)
    run(m, size, sys.argv[2:])
