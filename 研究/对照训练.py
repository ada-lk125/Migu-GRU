"""关键词重新统计，神经网络对照冻结主干后微调单独的预测头。"""

import argparse
import json
import random
from collections import Counter, defaultdict
from math import log1p
from pathlib import Path

import torch

from GRU.训练 import PATHS, dataset
from 关键词.推理 import clean, grams
from 对照 import METHODS


def fit_weights(rows, targets):
    docs = Counter()
    counts = defaultdict(Counter)
    common = Counter(i for ys in targets for i in ys)
    for r, ys in zip(rows, targets):
        for g in grams(clean(r["input"])):
            docs[g] += 1
            counts[g].update(ys)
    prior = {i: n / len(rows) for i, n in common.items()}
    model = {}
    for g, occur in docs.items():
        pairs = []
        for i, positive in counts[g].items():
            p = (positive + 3 * prior[i]) / (occur + 3)
            weight = p * (len(g) - 1) * log1p(positive)
            pairs.append((i, round(weight, 5)))
        model[g] = sorted(pairs, key=lambda x: -x[1])[:4]
    return model


def train(a):
    rows = dataset("10123")
    targets = [sorted(PATHS.index(p) for p in r["target"].splitlines()) for r in rows]
    a.out.mkdir()
    if a.method == "keyword":
        model = dict(
            weights=fit_weights(rows, targets),
            fallback=Counter(i for t in targets for i in t).most_common(1)[0][0],
        )
        (a.out / "规则.json").write_text(json.dumps(model, ensure_ascii=False))
        return
    ix = list(range(len(rows)))
    random.Random(42).shuffle(ix)
    torch.manual_seed(42)
    if a.method == "qwen":
        import mlx.optimizers as optim

        from Qwen.推理 import components, mx, nn, prompt, unit_features

        m, t, net, *_ = components()
        opt = optim.AdamW(learning_rate=0.0001)

        def objective(model, x, y):
            return nn.losses.binary_cross_entropy(
                model(x), y, with_logits=True, reduction="mean"
            )

        grad = nn.value_and_grad(net, objective)
    else:
        if a.method == "bert":
            from 中文BERT.推理 import components

            t, device, m = components()
            net = m.classifier
        else:
            from 中文T5.推理 import components, count_input

            t, device, m, net = components()
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
    for step, i in enumerate(range(0, len(ix), 8), 1):
        b = ix[i : i + 8]
        texts = [rows[j]["input"] for j in b]
        y = torch.zeros(len(b), 80)
        for j, k in enumerate(b):
            y[j, targets[k]] = 1
        if a.method == "qwen":
            x = unit_features(m, [prompt(t, s) for s in texts])
            loss, g = grad(net, x, mx.array(y.tolist()))
            opt.update(net, g)
            mx.eval(net.parameters(), opt.state)
        else:
            opt.zero_grad()
            with torch.no_grad():
                batch = t(
                    [clean(x) for x in texts],
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                    return_token_type_ids=False,
                ).to(device)
                x = (
                    m.bert(**batch).pooler_output
                    if a.method == "bert"
                    else count_input(
                        m.encoder(**batch).last_hidden_state, batch["attention_mask"]
                    )
                )
            loss = (
                torch.nn.functional.binary_cross_entropy_with_logits(
                    net(x), y.to(device)
                )
                if a.method == "bert"
                else torch.nn.functional.cross_entropy(
                    net(x), y.sum(1).long().to(device) - 1
                )
            )
            loss.backward()
            opt.step()
        if step == a.steps:
            break
    print(a.method, step, loss.item())
    if a.method == "qwen":
        net.save_weights(str(a.out / "qwen.safetensors"))
    else:
        torch.save(net.state_dict(), a.out / (a.method + ".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("--steps", type=int, default=0, help="默认一轮，关键词固定全量统计")
    p.add_argument("--out", type=Path, required=True)
    train(p.parse_args())
