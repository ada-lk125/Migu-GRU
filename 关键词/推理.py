import json
import re
from collections import defaultdict
from pathlib import Path

from GRU.补选 import HIST, clean, combinations, hit

PATTERNS = {
    2: r"赛程|对阵表|赛历|什么时候|何时|几点|哪天|几号(开|打|比)|[下次]一[场轮]|后续安排|开赛时间|比赛时间|[谁哪].{0,3}(对手|打谁)",
    3: r"比分|几比几|赛果|比赛结果|最终结果|赢了?几分|分差|谁赢|谁取胜|结果如何|战成多少",
    4: r"首发|出场阵容|双方阵容|替补名单",
    5: r"怎么进|谁进球|谁进的|比赛经过|关键回合|清台用|进球时间|进球经过|关键攻防|关键局次|得分过程|逐球|比赛过程|点球大战细节|那一球",
    6: r"技术统计|关键数据|全场数据|本场数据|控球率|角球(数|量)|射门次数|全场统计|比赛数据|单场数据|[对vs阵].{0,16}数据统计",
    8: r"什么场馆|哪个球场|在哪里踢|在哪里进行|比赛地点|比赛场地|时间和地点|何时在哪里",
    10: r"排名|排行榜|世界第|位居|名列|排名第几|前十(都|有)",
    11: r"积分榜|小组积分|多少积分|积分多少|积分第",
    12: r"场均|个人数据|球员数据|进球数|助攻数|累计出场|赛季得分|拿了多少分|得了多少分|核心球员数据",
    13: r"球队数据|球队统计|球队场均|队伍场均",
    14: r"结束了[吗没]|打完了[吗没]|开始了[吗没]|开赛了[吗没]",
    21: r"现在效力|目前效力|现在在哪个俱乐部|分别在哪些俱乐部|现在在哪个队|现效力",
    22: r"主教练|教练是谁|教练是",
    23: r"伤病|伤停|伤员|伤势|受伤",
    24: r"效力过|转会历史|转会经历|曾效力|以前在哪些队",
    30: r"回放|回看|录像|录播|重播|集锦|视频|片段|完整版|画面|图片|直播|转播|在哪看|哪里能看|哪里可以看",
    36: r"比赛规则|赛制|得分规则|什么叫|是什么意思|是指进了几个球|规则是什么|规则是啥|[单双]打规则",
    37: r"排名.{0,7}规则|最佳.{0,5}站如何选取|排名怎么计算",
    38: r"晋级规则|出线规则|如何出线|怎么晋级|晋级条件",
    39: r"积分规则|能获得.{0,5}排名积分|积分怎么[算计]",
    40: r"身高|多高|多大年龄|哪年出生|球员资料|个人简介|哪里人|出生于|出生地",
    41: r"技术特点|技术特色|打法特点",
    50: r"队员名单|队员有哪些|球队名单|参赛名单|大名单",
    51: r"球衣.{0,5}几号|几号.{0,4}球衣|球衣号码|穿多少号",
    58: r"赛后总结|赛后复盘",
    64: r"战术分析|战术复盘|战术变化",
}
INTENT = {k: re.compile(v) for k, v in PATTERNS.items()}
ACTION = re.compile(
    r"进球.{0,5}(集锦|片段|镜头)|(绝杀|点球|晃倒|扑救|红牌|犯规|关键球|精彩得分).{0,16}(画面|片段|集锦|回放|视频|图片)|回看.{0,20}(关键球|精彩得分)|\d+拍"
)
FULL = re.compile(r"完整版|完整比赛|全场回放|全程|整场")


def grams(text, start=2):
    return {
        text[i : i + n]
        for n in range(start, 5)
        for i in range(len(text) - n + 1)
        if not text[i : i + n].isdigit()
    }


def intents(text):
    ids = {i for i, rx in INTENT.items() if rx.search(text)}
    if 30 in ids:
        if not FULL.search(text) and ACTION.search(text):
            ids.add(5)
        if re.search(r"直播时间|几点(直播|转播)", text) and not re.search(
            r"哪里|哪个台|在哪|看直播", text
        ):
            ids.discard(30)
        elif not re.search(r"几点|什么时候|开赛时间|时间.*哪里|赛程|以及|还要", text):
            ids.difference_update({2, 3})
    if 6 in ids and not re.search(r"进球经过|进球过程|谁进球|逐球|怎么进|以及", text):
        ids.discard(5)
    if 13 in ids and not re.search(r"个人|球员|以及", text):
        ids.discard(12)
    if 39 in ids or 37 in ids:
        ids.difference_update({10, 11, 36} if 39 in ids else {10, 36})
    if 21 in ids and 24 in ids and not re.search(r"分别|以及|[,，、]|还有", text):
        ids.discard(21)
    if 3 in ids and re.search(r"各场|每场|所有比赛|本轮|第.{0,4}轮赛果|比分汇总", text):
        ids.add(2)
    return ids


def infer_one(q, model):
    text = clean(q)
    intent = intents(text)
    learned = defaultdict(float)
    for g in grams(text):
        for idx, weight in model["weights"].get(g, []):
            learned[idx] = max(learned[idx], weight)
    if intent:
        return sorted(intent)
    if learned:
        return [max(sorted(learned), key=learned.get)]
    return [model["fallback"]]


def keyword_extra(question):
    s = clean(question)
    combos = combinations(question)
    if combos == [(10, 12)]:
        return [10, 12]
    if (
        hit(r"进了.{0,3}个球|打进.{0,3}个球|进球数|累计进球", s)
        and (
            hit(HIST, s)
            or hit(
                r"[2０][0０][0-9０-９]{2}年.{0,20}(杯|联赛|赛季|友谊赛)|二[零〇][零一二三四五六七八九]{2}年",
                s,
            )
        )
        and not hit(r"比分|几比几|谁进球|进球时间|哪一球", s)
    ):
        return [12]
    return []


def predictor(extra=None):
    model = json.loads(
        (
            extra / "规则.json" if extra else Path(__file__).with_name("规则.json")
        ).read_text()
    )
    return lambda texts: [keyword_extra(t) or infer_one(t, model) for t in texts]
