"""统一接口。默认使用现用 A3，候选版本仅在显式指定时运行。"""

import argparse
import json
import sys
import numpy as np
import torch
from GRU.训练 import ROOT, SEEDS, PATHS, load, forward
from GRU.融合 import sequence, features, predict, decode


def paths(nums):
    return [[PATHS[i] for i in row] for row in nums]


class Candidate:
    def __init__(self, full):
        weights = ROOT / "候选/拟合"
        self.models = []
        for seed in SEEDS:
            pair = {k: load(weights / f"R-{seed}-{k}.pt") for k in ("seq", "B")}
            with np.load(weights / f"融合-{seed}.npz") as z:
                self.models.append((pair, z["coef"], z["bias"]))
        self.semantic = None
        if full:
            from GRU import 卷积, 语义

            self.conv = [卷积.load(ROOT / f"候选/卷积/R-{s}.pt") for s in SEEDS]
            self.semantic = 语义.Predictor()

    @torch.inference_mode()
    def score(self, texts):
        multi = []
        for pair, w, bias in self.models:
            a = forward(*pair["seq"], "seq", texts)
            b = forward(*pair["B"], "B", texts)["B"]
            x, valid = features(texts, *sequence(a["seq_logits"], a["seq_offsets"]), b)
            multi.append(predict(x, valid, w, bias)[0])
        p = np.mean(multi, 0)
        if self.semantic:
            from GRU.卷积 import logits

            conv = np.mean([logits(*m, texts).sigmoid().numpy() for m in self.conv], 0)
            p = 0.50 * p + 0.25 * (conv + self.semantic(texts))
        return p

    def __call__(self, texts):
        return paths(decode(self.score(texts), 0.35)) if texts else []


def make(name="A3"):
    if name == "A3":
        from GRU.按需推理 import LazyGRUPredictor

        return LazyGRUPredictor().predict
    if name == "关键词":
        from 关键词.推理 import predictor

        f = predictor()
        return lambda texts: paths(f(texts))
    if name not in ("轻量", "候选"):
        raise ValueError(name)
    return Candidate(name == "候选")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--模型", choices=["关键词", "A3", "轻量", "候选"], default="A3")
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--问题")
    inputs.add_argument("--jsonl", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    net = make(args.模型)
    if args.jsonl:
        for line in sys.stdin:
            r = json.loads(line)
            print(
                json.dumps({"id": r.get("id"), "paths": net([r["input"]])[0]}, ensure_ascii=False),
                flush=True,
            )
    else:
        print(json.dumps(net([args.问题])[0], ensure_ascii=False))
