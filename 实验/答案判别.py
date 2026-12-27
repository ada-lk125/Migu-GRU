"""用相同的候选比较 Qwen3 完整答案判别与 Gemma4 约束选择。"""

import json, sys, time, unicodedata
from pathlib import Path
import numpy as np, torch
from GRU.训练 import read, BASE, PATHS, DEV, ids
from 实验.回归200 import OUT
from GRU.融合 import decode
from 预测 import make

CACHE = Path.home() / "Library/Caches/migu-200"
# 本机只读缓存。缺文件时用 python -m 实验.答案判别 download 恢复模型。
WEIGHTS = {
    "Qwen/Qwen3-Reranker-0.6B": (
        "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        "27cd75a405b9c1b46b59abfd88aaa209e6fed2a1972cde9b70e7659537c5e65b",
    ),
    "mlx-community/gemma-4-e2b-it-4bit": (
        "238767527555cb75a05732a84dff5d6ba0dd6809",
        "038e39a37a7667373d2c3991375446b10c96ae1d717a68674870343db376b76e",
    ),
}


def checkweights(download=False):
    import hashlib

    sizes = {}
    for name, (rev, digest) in WEIGHTS.items():
        folder = CACHE / name.split("/")[-1]
        if download:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=name,
                revision=rev,
                local_dir=folder,
                allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
                ignore_patterns=["*/*"],
            )
        info = {}
        for f in sorted(folder.iterdir()):
            if (
                not f.is_file()
                or f.name == "parts.json"
                or f.suffix not in [".safetensors", ".json", ".txt", ".jinja"]
            ):
                continue
            h = hashlib.sha256()
            with f.open("rb") as fd:
                for b in iter(lambda: fd.read(2**20), b""):
                    h.update(b)
            info[f.name] = dict(SHA256=h.hexdigest(), bytes=f.stat().st_size)
        assert info["model.safetensors"]["SHA256"] == digest
        sizes[name] = dict(revision=rev, files=info)
    return sizes


DESC = {
    0: "赛事名称与具体赛事信息",
    1: "赛季信息",
    2: "赛程：需要找哪些场次、何时开球、对手或轮次对阵",
    3: "比分：已经确定的比赛胜负或实际赛果",
    4: "比赛首发、阵容、替补名单",
    5: "比赛事件：进球、判罚等具体回合、发生时间或找动作位置",
    6: "单场全队技术统计，如控球、射门次数",
    7: "主队客队身份",
    8: "比赛地点场馆",
    10: "排名或榜单名次",
    11: "积分数",
    12: "球员个人得分及其他统计数据",
    13: "球队累计数据",
    14: "比赛状态，如是否结束",
    15: "赛事赛制阶段与轮次关系",
    21: "球员现效力球队",
    22: "教练所属球队",
    23: "人物伤病事件记录",
    24: "转会经历和曾效力球队",
    25: "运动员荣誉",
    26: "球队荣誉",
    29: "运动员个人视频、集锦或图片",
    30: "赛事视频：比赛直播、整场回放或比赛片段",
    35: "赛事背景资料",
    36: "比赛规则、犯规和判罚依据",
    37: "排名规则",
    38: "晋级规则",
    39: "积分规则",
    40: "球员个人资料",
    41: "球员技术特点",
    50: "球队名单和球员位置",
    51: "球衣号码",
    52: "新闻消息",
    53: "采访",
    54: "伤病新闻",
    55: "转会新闻",
    56: "官方公告",
    57: "赛前前瞻报道",
    58: "赛后总结报道",
    59: "赛前看点",
    62: "分析球员表现原因",
    63: "分析球队表现原因",
    64: "战术与打法原因分析",
}


def explain(row):
    return " + ".join(DESC.get(k, PATHS[k]) for k in row)


def bags(x):
    t = "".join(c for c in unicodedata.normalize("NFKC", x).lower() if c.isalnum())
    return {t[i : i + n] for n in range(1, 4) for i in range(len(t) - n + 1)}


def neighbors(texts, k=3):
    train = read(BASE)
    from collections import defaultdict

    inv = defaultdict(list)
    vec = [bags(r["input"]) for r in train]
    for i, t in enumerate(vec):
        for a in t:
            inv[a].append(i)
    lengths = np.array([len(v) for v in vec])
    out = []
    for text in texts:
        ts = bags(text)
        inter = np.zeros(len(train))
        for t in ts:
            inter[inv[t]] += 1
        sim = inter / (len(ts) + lengths - inter).clip(1)
        best = np.argsort(-sim)[:k]
        out.append([(train[i]["input"], ids(train[i]), round(float(sim[i]), 4)) for i in best])
    return out


def pools(texts):
    p = make("候选").score(texts)
    a = make("A3")(texts)
    k = make("关键词")(texts)
    outs = []
    for s, b, i, j in zip(p, decode(p, 0.35), a, k):
        top = np.argsort(-s)[:3].tolist()

        def conv(r):
            return [PATHS.index(x) for x in r]

        pool = []
        for v in [b, conv(i), conv(j), top[:1], top[:2], top[1:2], top[2:], top[::2], top]:
            v = sorted(set(v))
            if v and v not in pool:
                pool.append(v)
        outs.append(pool[:6])
    return outs


class Rank:
    def __init__(self):
        sys.path.insert(0, str(CACHE / "mlx"))
        import mlx.core as mx
        from mlx_lm import load

        mx.set_cache_limit(128 * 1024 * 1024)
        self.m, self.t = load(str(CACHE / "Qwen3-Reranker-0.6B"))
        self.mx = mx
        self.w = self.m.model.embed_tokens(
            mx.array([self.t.convert_tokens_to_ids(k) for k in ["no", "yes"]])
        )

    def rank(self, texts, options):
        prompts = []
        for q, sets in zip(texts, options):
            for row in sets:
                prompts.append(
                    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n<Instruct>: Select exactly the required sports data for the question. Reject a set with missing or unnecessary sources.\n<Query>: '
                    + q
                    + "\n<Document>: "
                    + explain(row)
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
        mx = self.mx
        enc = [self.t.encode(x, add_special_tokens=False) for x in prompts]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        vals = np.zeros(len(enc))
        start = time.time()
        for j in range(0, len(enc), 8):
            block = order[j : j + 8]
            tok = [enc[k] for k in block]
            lens = [len(x) for x in tok]
            width = (max(lens) + 15) // 16 * 16
            t = mx.array([x + [0] * (width - len(x)) for x in tok])
            # 因果注意力。右侧补齐内容不会影响每条输入末尾的有效位置。
            h = self.m.model(t)[mx.arange(len(tok)), mx.array(lens) - 1]
            z = np.array((h @ self.w.T).astype(mx.float32))
            assert np.isfinite(z).all()
            vals[block] = z[:, 1] - z[:, 0]
            if j % 80 == 0:
                print("rerank", j, len(prompts), round(time.time() - start, 1), flush=True)
        return [x.tolist() for x in np.split(np.array(vals), np.cumsum(list(map(len, options)))[:-1])]


class Gem:
    def __init__(self):
        sys.path.insert(0, str(CACHE / "mlx"))
        import mlx.core as mx
        from mlx_lm import load

        mx.set_cache_limit(128 * 1024 * 1024)
        self.m, self.t = load(str(CACHE / "gemma-4-e2b-it-4bit"))
        self.mx = mx
        self.letters = [self.t.encode(x, add_special_tokens=False)[-1] for x in "ABCDEF"]
        assert len(set(self.letters)) == 6

    def rank(self, texts, options, few=True):
        examples = neighbors(texts) if few else [[]] * len(texts)
        scores = []
        tokens = []
        for j, (q, sets, ns) in enumerate(zip(texts, options, examples)):
            prompt = "为体育问题选择恰好够用的一组资料。必须全部覆盖，不能多选。若要先查哪些场次才知道各场比分，赛程和比分都要；已给对阵直接查比分。按动作找视频要事件和视频。整场回放只需视频。\n"
            prompt += "".join(f"例：{s} → {explain(y)}\n" for s, y, _ in ns)
            prompt += (
                "问题："
                + q
                + "\n"
                + "\n".join(chr(65 + i) + ". " + explain(c) for i, c in enumerate(sets))
                + "\n从选项中只输出一个字母。"
            )
            encoded = self.t.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True
            )
            if hasattr(encoded, "input_ids"):
                encoded = encoded.input_ids
            tokens.append(encoded)
        mx = self.mx
        lm = self.m.language_model
        t0 = time.time()
        for j in range(0, len(tokens), 4):
            toks = tokens[j : j + 4]
            lengths = [len(z) for z in toks]
            width = (max(lengths) + 31) // 32 * 32
            h = lm.model(mx.array([z + [0] * (width - len(z)) for z in toks]))[
                mx.arange(len(toks)), mx.array(lengths) - 1
            ]
            logits = lm.model.embed_tokens.as_linear(h) if lm.tie_word_embeddings else lm.lm_head(h)
            v = logits[:, mx.array(self.letters)]
            cap = lm.final_logit_softcapping
            if cap is not None:
                v = mx.tanh(v / cap) * cap
            z = np.array(v.astype(mx.float32))
            assert np.isfinite(z).all()
            scores.extend([s[: len(sets)].tolist() for s, sets in zip(z, options[j : j + 4])])
            if j % 20 == 0:
                print("Gemma", j, len(texts), round(time.time() - t0, 1), flush=True)
        return scores


def apply(options, scores, margin):
    return [v[0 if max(s) - s[0] <= margin else int(np.argmax(s))] for v, s in zip(options, scores)]


def analyze(tag, options, z, dev):
    from 实验.交叉验证 import truth, report
    from GRU.融合 import mask

    out = OUT / (tag + "开发.json")
    trials = {}
    for d in [0, 1, 2, 4]:
        pred = apply(options, z, d)
        trials[str(d)] = report(truth(dev), mask(pred))
    selected = min(trials, key=lambda d: (-trials[d][0], trials[d][2], trials[d][4]))
    print(tag, trials, selected)
    out.write_text(
        json.dumps(
            dict(
                阈值=int(selected),
                结果=trials,
                覆盖=sum(ids(q) in c for q, c in zip(dev, options)),
                逐题=[dict(id=q["id"], 候选=c, 分数=s) for q, c, s in zip(dev, options, z)],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "download":
        checkweights(True)
        sys.exit()
    dev = read(DEV)
    texts = [r["input"] for r in dev]
    pool = OUT / "开发候选.json"
    if not pool.exists():
        pool.write_text(json.dumps(pools(texts)))
    opts = json.loads(pool.read_bytes())
    if sys.argv[1] == "Qwen":
        analyze("Qwen", opts, Rank().rank(texts, opts), dev)
    else:
        g = Gem()
        for few in (False, True):
            analyze("Gemma示例" if few else "Gemma", opts, g.rank(texts, opts, few), dev)
