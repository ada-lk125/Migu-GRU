"""保留旧版 A3 默认推理。"""
import torch
from torch import nn
import re
from pathlib import Path
from .公共 import LABELS, checked, clean, encode
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

HIDDEN = 64


class PathGRU(nn.Module):
    def __init__(self, n_chars, n_paths):
        super().__init__()
        self.eos = n_paths
        self.bos = n_paths + 1
        # 每个字查一行向量，0 留给补齐。
        self.char_embedding = nn.Embedding(n_chars, HIDDEN, padding_idx=0)
        self.encoder = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.label_embedding = nn.Embedding(n_paths + 2, HIDDEN)
        self.keys = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.query = nn.Linear(HIDDEN, HIDDEN)
        self.energy = nn.Linear(HIDDEN, 1, bias=False)
        self.decoder = nn.GRUCell(2 * HIDDEN, HIDDEN)
        self.output = nn.Linear(HIDDEN, n_paths + 1)

    def start(self, questions):
        lengths = torch.tensor([len(x) for x in questions])
        x = pad_sequence(questions, batch_first=True)
        packed = pack_padded_sequence(
            self.char_embedding(x), lengths, batch_first=True, enforce_sorted=False
        )
        states, hidden = self.encoder(packed)
        states, _ = pad_packed_sequence(states, batch_first=True)
        return hidden[0], (states, self.keys(states), x.ne(0))

    def step(self, previous_label, hidden, memory):
        states, keys, mask = memory
        scores = self.energy(
            torch.tanh(keys + self.query(hidden).unsqueeze(1))
        ).squeeze(-1)
        # 屏蔽填充字符，再按当前解码状态分配注意力。
        attention = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        context = torch.bmm(attention.unsqueeze(1), states).squeeze(1)
        hidden = self.decoder(
            torch.cat((self.label_embedding(previous_label), context), dim=1), hidden
        )
        return self.output(hidden), hidden

    @torch.no_grad()
    def predict(self, question):
        hidden, memory = self.start([question])
        previous = self.bos
        result = []
        for _ in range(self.eos + 1):
            logits, hidden = self.step(torch.tensor([previous]), hidden, memory)
            # 首步禁止停止，后续只允许更大编号或 EOS。
            if result:
                logits[0, : previous + 1] = -torch.inf
            else:
                logits[0, self.eos] = -torch.inf
            previous = int(logits.argmax(1).item())
            if previous == self.eos:
                break
            result.append(previous)
        return result


class SetGRU(nn.Module):
    def __init__(self, vocab_size, n_paths, bi=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, HIDDEN, padding_idx=0)
        self.encoder = nn.GRU(HIDDEN, HIDDEN, batch_first=True, bidirectional=bi)
        self.head = nn.Linear(HIDDEN * (1 + bi), n_paths)

    def forward(self, questions):
        x = pad_sequence(questions, batch_first=True)
        lengths = torch.tensor([len(q) for q in questions])
        packed = pack_padded_sequence(
            self.embedding(x), lengths, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        return self.head(hidden.transpose(0, 1).flatten(1))


TIME = r"赛程|何时|什么时候|几点|哪天|什么时间|开赛时间|下一场|下一轮"
SCORE = r"比分|几比几|打成多少|结果|赛果|谁赢"
REPLAY = r"回放|回看|重播|录播|完整(视频|比赛)|完整版|全程|整场|全场录像"
WATCH = r"转播|直播|在哪看|哪里.{0,3}看|哪个台|哪[里儿].{0,4}(播|看)|画面|录像|回放|视频|片段|集锦|图片|镜头"
EVENT = r"(进球|关键球|绝杀|晃倒|扑救|红牌|犯规|精彩得分|点球|抢断|回合|扣杀)"
EVENT_TIMED = (
    r"(首盘|决胜局|末节|本场|半场|\d+拍|第.{1,4}(局|球|节)|对阵|[vV][sS]|\d[：:-]\d)"
)
RANK = r"排名|排行榜|榜单|最高|最低|最多|最少|前.{1,3}(名|球员)"
PLAYERS = r"球员|选手|得分王|助攻王|射手"
HIST = r"历史|生涯|职业|本赛季|当赛季|当前赛季|场均|全联盟"
STATS = r"命中率|得分|助攻数|三分球|篮板|进球数|抢断数|射门"
TECH = r"技术统计|关键数据|控球率|角球[数量]|射门次数|全场数据|比赛数据|本场数据"
PREDICT = r"预测|预计|胜率|可能打成|推荐比分|猜"


def hit(expr, text):
    return bool(re.search(expr, text, re.I))


def combinations(question):
    s = clean(question)
    if hit(PREDICT, s):
        return []
    pairs = []
    if hit(REPLAY, s) and hit(r"完整版|全程|整场|完整比赛|全场回放|全场录像", s):
        return []
    if hit(TIME, s) and hit(r"哪里|什么地方|地点|哪个球场|哪个场馆|在哪", s):
        if hit(WATCH, s) or hit(r"在哪个台|直播入口|电视上", s):
            pairs.append((2, 30))
        elif hit(
            r"时间.{0,5}(和|与|及|、).{0,3}地点|比赛分别在哪里|哪里进行|在哪里踢|在哪打|哪个球场|哪个场馆",
            s,
        ):
            pairs.append((2, 8))
    if hit(r"几点|何时|什么时候|开赛时间|比赛时间", s) and hit(
        r"哪里.{0,4}(转播|直播|能看)|哪个台|哪里能看|在哪看|什么频道", s
    ):
        pairs.append((2, 30))
    if hit(SCORE, s):
        explicit = hit(
            r"赛程.{0,12}(赛果|比分|结果)|比分.{0,10}(赛程|各场)|各场|每一场|所有比赛|逐场|各队.{0,6}赛果|第.{1,5}轮.{0,3}赛果",
            s,
        )
        if explicit:
            pairs.append((2, 3))
        if hit(r"(比赛)?(结束|打完|完赛)了?[吗没]|(是否|有没有)(结束|打完)", s):
            pairs.append((3, 14))
        if hit(r"谁进球|怎么进|进球时间|有.{1,12}进球没有|谁进的", s):
            pairs.append((3, 5))
    if hit(r"赛程|赛历", s) and hit(r"积分榜|积分排名", s) and not hit(SCORE, s):
        pairs.append((2, 11))
    if hit(r"积分榜|小组积分", s) and hit(r"晋级规则|出线规则|晋级条件", s):
        pairs.append((11, 38))
    if hit(r"(联赛|赛季|战绩).{0,10}排名|排名.{0,3}(还有|以及)", s) and hit(
        r"伤员|伤停|伤病", s
    ):
        pairs.append((10, 23))
    if (
        hit(WATCH, s)
        and hit(EVENT, s)
        and not hit(REPLAY, s)
        or (hit(r"回放|回看", s) and hit(EVENT, s) and hit(EVENT_TIMED, s))
    ):
        if hit(EVENT_TIMED, s) or hit(r"(进球|绝杀|关键球)(的)?(集锦|片段|画面)", s):
            pairs.append((5, 30))
    if hit(RANK, s) and hit(STATS, s) and (hit(PLAYERS, s) or hit(HIST, s)):
        pairs.append((10, 12))
    unique = sorted(set(pairs))
    return unique


FULL = r"完整版|完整比赛|全程|整场|全场回放"


def gru_clear(s):
    if (
        hit(FULL, s)
        and (hit(WATCH, s) or hit(r"回看", s))
        and not hit(r"赛程|几比几|以及|同时", s)
    ):
        return {30}
    if hit(r"晋级规则|出线规则|晋级条件", s) and not hit(r"积分榜|比分|赛程|以及", s):
        return {38}
    if hit(r"谁进的|怎么进的|进球经过|怎么打进|进球是怎么", s) and not hit(
        r"回放|视频|片段|以及统计", s
    ):
        return {5}
    if hit(SCORE, s) and hit(
        r"各场|每一场|全部的.{0,7}(播|列|展|看|给)|所有比赛|逐场", s
    ):
        return {2, 3}
    return set()


def narrow(base, alt, pairs, *, trust_parallel=False):
    if len(pairs) != 1:
        return base
    pair = set(pairs[0])
    had = set(base)
    if trust_parallel and set(alt) == pair and len(had) == 1:
        return sorted(pair)
    if len(had) > 1 and had != pair:
        return base
    if had <= pair:
        return sorted(pair)
    return base


class Baseline:
    def __init__(self):
        root = Path(__file__).parent / "A3"
        self.vocab = None
        for key, cls in [("seq", PathGRU), ("par", SetGRU)]:
            w = torch.load(checked(root / (key + ".pt")), map_location="cpu", weights_only=True)
            if self.vocab is None:
                self.vocab = w["vocab"]
            if list(w["paths"]) != LABELS or self.vocab != w["vocab"] or w.get("threshold", 0.4) != 0.4:
                raise ValueError(f"A3 配置异常 {key}")
            net = cls(len(self.vocab) + 2, len(LABELS))
            net.load_state_dict(w["weights"])
            setattr(self, key, net.eval())

    @torch.inference_mode()
    def one(self, text):
        q = encode(text, self.vocab)
        raw = self.seq.predict(q)
        clear, pairs = gru_clear(clean(text)), combinations(text)
        alt = []
        if clear or (len(pairs) == 1 and len(raw) == 1 and raw[0] not in pairs[0]):
            p = self.par([q])[0].sigmoid()
            alt = (p >= 0.4).nonzero().flatten().tolist() or [int(p.argmax())]
        ids = alt if clear and set(alt) == clear else narrow(raw, alt, pairs, trust_parallel=True)
        return [LABELS[i] for i in ids]

    def __call__(self, texts):
        return self.one(texts) if isinstance(texts, str) else [self.one(q) for q in texts]
