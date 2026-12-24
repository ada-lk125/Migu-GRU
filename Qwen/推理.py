import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from GRU.补选 import clean, combinations, hit
from 关键词.推理 import intents


def prompt(tokenizer, s):
    # The target starts at a hard token boundary after the final colon.
    return tokenizer.encode(
        "体育问题：" + clean(s) + "\n路径编号：", add_special_tokens=False
    )


def output_matrix(model, tokens):
    embedding = model.language_model.model.embed_tokens
    ix = mx.array(tokens)
    if isinstance(embedding, nn.QuantizedEmbedding):
        weight = mx.dequantize(
            embedding.weight[ix],
            embedding.scales[ix],
            embedding.biases[ix] if embedding.biases is not None else None,
            group_size=embedding.group_size,
            bits=embedding.bits,
            mode=embedding.mode,
        )
    else:
        weight = embedding.weight[ix]
    mx.eval(weight)
    return weight


def predict(model, encoded, tokens, weights):
    out = []
    for prefix in encoded:
        ids = []
        cache = model.make_cache()
        x = mx.array([prefix])
        for _ in tokens:
            hidden = model.language_model.model(x, cache=cache)[0, -1, :]
            scores = (hidden @ weights.T).astype(mx.float32)
            start = ids[-1] + 1 if ids else 0
            stop = len(tokens) - 1 if not ids else len(tokens)
            selected = int(mx.argmax(scores[start:stop]).item()) + start
            if selected == len(tokens) - 1:
                break
            ids.append(selected)
            x = mx.array([[tokens[selected]]])
        out.append(ids)
    return out


def unit_features(model, questions):
    ends = mx.array([len(row) - 1 for row in questions])
    width = max(len(row) for row in questions)
    x = mx.array([row + [0] * (width - len(row)) for row in questions])
    h = model.language_model.model(x).astype(mx.float32)
    idx = mx.arange(len(questions))
    last = h[idx, ends]
    mask = (mx.arange(width)[None, :] <= ends[:, None]).astype(mx.float32)
    avg = (h * mask[..., None]).sum(1) / (ends + 1)[:, None]
    y = mx.concatenate([last, avg], axis=1)
    y = y / mx.sqrt(mx.mean(mx.square(y), axis=1, keepdims=True) + 1e-6)
    mx.eval(y)
    return y


def decode(probs, threshold):
    picked = []
    for row in probs:
        path = [i for i, v in enumerate(row) if v >= threshold]
        picked.append(path or [max(range(len(row)), key=row.__getitem__)])
    return picked


def head(width, outputs):
    return nn.Sequential(nn.Linear(width, 192), nn.GELU(), nn.Linear(192, outputs))


def components():
    folder = Path(__file__).parent
    m, t = load(folder / "基础", adapter_path=str(folder))
    m.eval()
    tokens = [
        r["token"] for r in json.loads((folder / "路径编号.json").read_text())
    ] + [t.eos_token_id]
    base = output_matrix(m, tokens)
    seq = mx.load(str(folder / "输出层.safetensors"))["weight"]
    net = head(2048, 80)
    net.load_weights(str(folder / "并行路径.safetensors"))
    net.eval()

    return m, t, net, tokens, base, seq


def predictor(extra=None):
    m, t, net, tokens, base, seq = components()
    if extra:
        net.load_weights(str(extra / "qwen.safetensors"))

    def run(texts):
        out = []
        for i in range(0, len(texts), 24):
            chunk = texts[i : i + 24]
            q = [prompt(t, x) for x in chunk]
            alt = decode(mx.sigmoid(net(unit_features(m, q))).tolist(), 0.5)
            for text, a, b, c in zip(
                chunk, predict(m, q, tokens, base), predict(m, q, tokens, seq), alt
            ):
                pairs = combinations(text)
                s = clean(text)
                signal = intents(s)
                y = list(pairs[0]) if len(pairs) == 1 and set(a) <= set(pairs[0]) else a
                if (
                    y == a
                    and len(signal) == 1
                    and (set(c) == signal or signal == {10} and set(b) == signal)
                ):
                    y = sorted(signal)
                if (
                    signal == {3}
                    and hit(r"全场比分|半场比分|几比几|比分多少|比分是多少", s)
                    and set(b) == {3}
                ):
                    y = b
                out.append(y)
        return out

    return run
