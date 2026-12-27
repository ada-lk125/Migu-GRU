"""IBM Granite Embedding 多语 311M r2 冻结编码；按原折拟合多标签分类头并做近邻投票。

首次运行 .venv/bin/python -B -m 实验.语义新 --download
复跑时省去 --download。模型权重仅从固定提交下载；推理阶段全部离线。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / "Library/Caches/migu-emb"
REPO = "ibm-granite/granite-embedding-311m-multilingual-r2"
REV = "44399559930365213510b1ee2eb15ded83374f0e"
MODEL = CACHE / REPO.split("/")[-1]
OUT = ROOT / "结果/语义新"
LABELS = json.loads((ROOT / "GRU/目录.json").read_text())
HASH = {
    "model.safetensors": "dcb6431bfa6e817fe100a2b0521360cec3383963b03fa966b685de18ca310d31",
    "tokenizer.json": "0087c868b33bad550a78a08d19798cfd7f713cde4f020803b8f51f405503e15f",
    "tokenizer_config.json": "7947bdf0378520e69ca412b8c4dacd1cffa8aef099f851fdd5c65aa27c6b36a0",
    "special_tokens_map.json": "cb9e60dcf4d8d314315cb3e761fe4c2e664fda8dbf66d7815372b2639e381182",
    "config.json": "e1e3fc842a8e0537e25d6e4c93879698b92ae96722e8c162bef334b57978a3b0",
}
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["HF_HOME"] = str(CACHE)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from torch.nn import functional as F


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def check_model(download=False):
    if download:
        MODEL.mkdir(exist_ok=True, parents=True)
    for name, expected in HASH.items():
        path = MODEL / name
        if download and not path.exists():
            import subprocess
            url = f"https://huggingface.co/{REPO}/resolve/{REV}/{name}"
            tmp = path.with_suffix(path.suffix + ".part")
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "360", url, "-o", str(tmp)], check=True)
            if sha(tmp) != expected:
                raise ValueError(f"{name} 下载校验未通过")
            tmp.replace(path)
        if sha(path) != expected:
            raise ValueError(f"{name} 校验未通过")


def load_encoder():
    from transformers import AutoTokenizer, AutoModel
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    net, info = AutoModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, dtype=dtype,
        attn_implementation="eager", output_loading_info=True
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(info)
    return tokenizer, net.eval().to(dev)


@torch.inference_mode()
def encode(texts, tokenizer, net, verbose=False):
    # 无提示词。官方相似度采用最终层首 token，另提取中间层和末层正文平均。
    features = torch.empty(len(texts), 3, net.config.hidden_size)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(texts), 96):
        idx = order[start:start + 96]
        batch = tokenizer(
            [texts[i] for i in idx], padding=True, pad_to_multiple_of=8,
            max_length=256, truncation=True, return_tensors="pt",
            return_special_tokens_mask=True, return_token_type_ids=False,
        ).to(net.device)
        keep = (batch["attention_mask"] * (1 - batch.pop("special_tokens_mask"))).unsqueeze(-1).float()
        layers = net(**batch, output_hidden_states=True).hidden_states
        pools = [layers[-1][:, 0].float()]
        for h in (layers[-9], layers[-1]):
            pools.append((h.float() * keep).sum(1) / keep.sum(1).clamp_min(1))
        features[idx] = torch.stack(pools, 1).cpu()
        if not torch.isfinite(features[idx]).all():
            raise ValueError(f"非有限值出现在批次 {start}")
        if verbose and (start % 960 == 0 or start + 96 >= len(texts)):
            print(f"{net.device} 编码 {start + len(idx)}/{len(texts)}", flush=True)
    if not torch.isfinite(features).all():
        raise ValueError("编码产生非有限值")
    return features


def cached_features(texts):
    key = hashlib.sha256(json.dumps([REV, "cls-mid14-mean22-fp32", texts]).encode()).hexdigest()
    cache = CACHE / f"{key}.npy"
    if cache.exists():
        return torch.from_numpy(np.load(cache, allow_pickle=False))
    x = encode(texts, *load_encoder(), verbose=True).clone()
    with cache.with_suffix(".tmp").open("wb") as f:
        np.save(f, x.numpy())
    cache.with_suffix(".tmp").replace(cache)
    return x


def read_rows(name):
    return [json.loads(line) for line in (ROOT / f"数据/{name}集.jsonl").read_text().splitlines()]


def targets(rows):
    y = torch.zeros(len(rows), len(LABELS))
    for i, row in enumerate(rows):
        y[i, [LABELS.index(t) for t in row["target"].splitlines()]] = 1.
    return y


def make_head():
    from GRU.语义 import make_head
    return make_head(768, 256)


@torch.enable_grad()
def fit(x, y, seed):
    # 均值、标准差、正例权重均只根据本轮训练行计算。
    torch.manual_seed(seed)
    center = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    a = (x - center) / scale
    n = y.sum(0)
    weight = ((len(y) - n) / n.clamp_min(1)).sqrt().clamp(1, 8)
    head = make_head()
    with torch.no_grad():
        head[-1].bias.copy_(((n + .1) * weight / (len(y) - n + .1)).log())
    opt = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.02)
    for _ in range(24):
        for ix in torch.randperm(len(y)).split(256):
            logits = head(a[ix])
            loss = F.binary_cross_entropy_with_logits(logits, y[ix], pos_weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return head.eval(), center, scale


@torch.no_grad()
def classify(x, state):
    head, center, scale = state
    return head((x - center) / scale).sigmoid()


@torch.no_grad()
def vote(x, bank, y):
    # 仅从训练库检索，按余弦相似度通过 softmax 加权。
    result = []
    for block in F.normalize(x).split(256):
        sim, idx = torch.topk(block @ bank.T, k=16)
        score = (sim / .03).softmax(1)
        result.append((score.unsqueeze(-1) * y[idx]).sum(1))
    return torch.cat(result) if result else torch.empty(0, len(LABELS))


def metrics(p, y, threshold=.4):
    choice = p >= threshold
    choice[~choice.any(1)] = F.one_hot(p[~choice.any(1)].argmax(1), len(LABELS)).bool()
    same = (choice == y).all(1)
    multi = y.sum(1) > 1
    return {
        "全对": int(same.sum()), "总数": len(y), "多项全对": int((same & multi).sum()),
        "多项漏选": int(((~choice & y.bool()).any(1) & multi).sum()),
        "单项多选": int(((choice.sum(1) > 1) & ~multi).sum()),
    }


def variants(p):
    mean = (p["首词"] + p["中层"] + p["末层"]) / 3
    return {**p, "分类": mean, "融合": .85 * mean + .15 * p["近邻"]}


def run(features, y, folds):
    from safetensors.torch import save_file
    result = {k: torch.full_like(y, float("nan")) for k in ["首词", "中层", "末层", "近邻"]}
    # 折外按原始行号回填，开发仅使用全部训练行。
    for fold in (0, 1, 2, -1):
        test = folds == fold
        train = (folds >= 0) & ~test
        assert not (train & test).any()
        labels = y[train]
        bank = F.normalize(features[train, 0])
        result["近邻"][test] = vote(features[test, 0], bank, labels)
        paths = {}
        for i, name in enumerate(["首词", "中层", "末层"]):
            params = fit(features[train, i], labels, 42 + i)
            result[name][test] = classify(features[test, i], params)
            print(fold, name, metrics(result[name][test], y[test]), flush=True)
            if fold == -1:
                head, center, scale = params
                paths.update({f"{i}.{k}": v for k, v in dict(head.state_dict(), center=center, scale=scale).items()})
        if fold == -1:
            paths.update(bank=bank, labels=labels)
            save_file(paths, OUT / "分类及检索.safetensors",
                      metadata={"encoder": REV, "labels": sha(ROOT / "GRU/目录.json"),
                                "train": sha(ROOT / "数据/训练集.jsonl")})
    assert all(torch.isfinite(p).all() for p in result.values())
    return variants(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    check_model(args.download)
    train, dev = read_rows("训练"), read_rows("开发")
    assert len(train) == 9896 and len(dev) == 101 and len(set(LABELS)) == 80
    from GRU.训练 import validate
    validate(train)
    rows = train + dev
    fold = torch.tensor([r["fold"] for r in train] + [-1] * len(dev))
    y = targets(rows)
    features = cached_features([r["input"] for r in rows])
    predictions = run(features, y, fold)
    stats = {"模型": REPO, "提交": REV, "训练": sha(ROOT/"数据/训练集.jsonl"),
             "开发集": sha(ROOT/"数据/开发集.jsonl"), "目录": sha(ROOT/"GRU/目录.json")}
    for split, ix in [("折外", fold >= 0), ("开发", fold < 0)]:
        stats[split] = {}
        for k, v in predictions.items():
            p = v[ix]
            stats[split][k] = metrics(p, y[ix])
            print(split, k, stats[split][k])
            name = "" if k == "融合" else "-" + k
            np.save(OUT / f"{split}{name}.npy", p.numpy())
    (OUT / "对照.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")


class Predictor:
    def __init__(self):
        from safetensors import safe_open
        check_model()
        self.heads = []
        with safe_open(OUT / "分类及检索.safetensors", framework="pt", device="cpu") as f:
            info = f.metadata()
            if info["encoder"] != REV or info["labels"] != sha(ROOT / "GRU/目录.json"):
                raise ValueError("编码器或路径目录和拟合时不一致")
            if info["train"] != sha(ROOT / "数据/训练集.jsonl"):
                raise ValueError("已有权重与训练数据不匹配")
            self.bank = f.get_tensor("bank")
            self.labels = f.get_tensor("labels")
            for i in range(3):
                head = make_head()
                head.load_state_dict({k: f.get_tensor(f"{i}.{k}") for k in head.state_dict()})
                self.heads.append((head.eval(), f.get_tensor(f"{i}.center"), f.get_tensor(f"{i}.scale")))
        self.tokenizer, self.net = load_encoder()

    @torch.inference_mode()
    def components(self, texts):
        x = encode(list(texts), self.tokenizer, self.net)
        p = {k: classify(x[:, i], self.heads[i]) for i, k in enumerate(("首词", "中层", "末层"))}
        p["近邻"] = vote(x[:, 0], self.bank, self.labels)
        return {k: v.numpy() for k, v in variants(p).items()}

    def scores(self, texts):
        return self.components(texts)["融合"]

    def __call__(self, texts):
        scores = self.scores(texts)
        return [[LABELS[i] for i in np.flatnonzero(row >= .4)] or [LABELS[row.argmax()]]
                for row in scores]


def make():
    return Predictor()


if __name__ == "__main__":
    main()
