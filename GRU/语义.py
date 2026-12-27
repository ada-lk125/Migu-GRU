"""冻结 BGE 中文编码器。训练折拟合分类头，输出折外或开发集概率。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "语义"
REPO = "BAAI/bge-small-zh-v1.5"
REV = "7999e1d3359715c523056ef9478215996d62a620"
MODEL = ROOT / "候选/语义" / REPO.split("/")[-1]
# HF 官方该 revision 的 Git blob ID。safetensors 对应 LFS SHA-256。
DIGEST = {
    "config.json": "f79ec8dfc5812a1d5d7d2e69253eb9054be2246d",
    "vocab.txt": "ca4f9781030019ab9b253c6dcb8c7878b6dc87a5",
    "tokenizer.json": "cdb3043fc938fc918c06e66cf704c2ba58f88747",
    "tokenizer_config.json": "3a59388f0fd1bd22dec2ce7902c1be8e1fb84107",
    "special_tokens_map.json": "a8b3208c2884c4efb86e49300fdd3dc877220cdf",
    "model.safetensors": "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
}

if __name__ == "__main__":
    os.environ["HF_HOME"] = str(OUT / "hf")
    os.environ["MPLCONFIGDIR"] = str(OUT / "mpl")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def check_model(download=False):
    MODEL.mkdir(exist_ok=True, parents=True)
    for name, expected in DIGEST.items():
        file = MODEL / name
        if file.exists():
            payload = file.read_bytes()
        elif download:
            import requests

            r = requests.get(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", timeout=90)
            r.raise_for_status()
            payload = r.content
        else:
            raise FileNotFoundError(f"{file} 缺失，可用 --download 下载官方版本")
        if len(expected) == 64:
            digest = hashlib.sha256(payload)
        else:
            digest = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload)
        if digest.hexdigest() != expected:
            raise ValueError(f"官方文件校验失败 {name}")
        if not file.exists():
            file.write_bytes(payload)


def load_data():
    def read(name):
        with (ROOT / "数据" / f"{name}.jsonl").open(encoding="utf8") as file:
            return [json.loads(line) for line in file]

    labels = json.loads((ROOT / "GRU" / "目录.json").read_text(encoding="utf8"))
    idx = {label: i for i, label in enumerate(labels)}
    assert len(labels) == len(idx) == 80
    train, dev = read("训练集"), read("开发集")
    from GRU.训练 import validate

    validate(train)
    rows = train + dev
    ids = np.array([r["id"] for r in rows], dtype=str)
    fold = np.array([r["fold"] for r in train] + [-1] * len(dev))
    assert set(fold[: len(train)]) == {0, 1, 2}
    y = torch.zeros(len(rows), len(labels))
    for i, r in enumerate(rows):
        y[i, [idx[k] for k in r["target"].splitlines()]] = 1
    return ids, fold, [r["input"] for r in rows], y


def load_encoder():
    from transformers import AutoTokenizer, AutoModel

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    encoder, info = AutoModel.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    if any(info[k] for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(info)
    encoder.eval()
    return tokenizer, encoder


@torch.inference_mode()
def encode(texts, tokenizer, encoder, verbose=False):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    features = torch.empty(len(texts), 3, 512)
    for start in range(0, len(texts), 64):
        take = order[start : start + 64]
        batch = tokenizer(
            [texts[i] for i in take],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            return_special_tokens_mask=True,
        )
        keep = (batch["attention_mask"] * (1 - batch.pop("special_tokens_mask"))).unsqueeze(-1)
        layers = encoder(**batch, output_hidden_states=True).hidden_states
        features[take, 0] = layers[-1][:, 0]
        for column, layer in enumerate(layers[-2:], 1):
            features[take, column] = (layer * keep).sum(1) / keep.sum(1).clamp_min(1)
        if verbose and start % 1280 == 0:
            print(f"提取冻结特征 {start + len(take)} / {len(order)}", flush=True)
    if not torch.isfinite(features).all():
        raise ValueError("嵌入包含非有限数值")
    return features


def get_features(texts):
    # 仅缓存逐条独立的冻结特征。各折统计量在下游单独拟合。
    key = hashlib.sha256(
        json.dumps([REV, "cls_mean3_mean4_v1", texts], ensure_ascii=False).encode()
    ).hexdigest()
    cache = OUT / f"特征-{key[:16]}.npy"
    if cache.exists():
        return torch.from_numpy(np.load(cache, allow_pickle=False))
    features = encode(texts, *load_encoder(), verbose=True)
    with cache.with_suffix(".tmp").open("wb") as file:
        np.save(file, features.numpy())
    cache.with_suffix(".tmp").replace(cache)
    return features


FEATURES = {"cls": [0], "mean3": [1], "mean4": [2], "joint": [0, 1], "all": [0, 1, 2]}


def make_head(width, hidden):
    if hidden > 0:
        head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, 80),
        )
    else:
        head = nn.Sequential(nn.Dropout(0.20), nn.Linear(width, 80))
    return head


def save_head(destination, variant, hidden, head, center, scale):
    from safetensors.torch import save_file

    tensors = dict(head.state_dict(), center=center, scale=scale)
    metadata = {
        "variant": variant,
        "hidden": str(hidden),
        "encoder": REV,
        "labels": hashlib.sha256((ROOT / "GRU" / "目录.json").read_bytes()).hexdigest(),
    }
    tmp = destination.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(destination)


class Predictor:
    """输入文本列表，返回 [N,80] 均值或 [种子数,N,80] 各种子概率。"""

    def __init__(self, seeds=(42, 43, 44)):
        from safetensors import safe_open

        check_model()
        self.heads = []
        label_hash = hashlib.sha256((ROOT / "GRU" / "目录.json").read_bytes()).hexdigest()
        for seed in seeds:
            with safe_open(
                str(ROOT / "候选/语义" / f"R-{seed}.safetensors"), framework="pt"
            ) as file:
                meta = file.metadata()
                if meta["encoder"] != REV or meta["labels"] != label_hash:
                    raise ValueError("编码器版本或目录不匹配")
                params = {name: file.get_tensor(name) for name in file.keys()}
            center, scale = params.pop("center"), params.pop("scale")
            head = make_head(len(center), int(meta["hidden"]))
            head.load_state_dict(params)
            self.heads.append((FEATURES[meta["variant"]], head.eval(), center, scale))
        if not self.heads:
            raise ValueError("至少指定一个种子")
        self.tokenizer, self.encoder = load_encoder()

    @torch.inference_mode()
    def __call__(self, texts, per_seed=False):
        if isinstance(texts, str):
            texts = [texts]
        features = encode(list(texts), self.tokenizer, self.encoder)
        results = []
        for indices, head, center, scale in self.heads:
            x = features[:, indices, :].flatten(1)
            p = head((x - center) / scale).sigmoid()
            results.append(p.numpy())
        stack = np.stack(results)
        return stack if per_seed else stack.mean(axis=0)


def predict(features, y, fit, test, seed, variant, hidden, epochs, save_to=None):
    torch.manual_seed(seed)
    x = features[:, FEATURES[variant], :].reshape(len(features), -1)
    xfit = x[fit]
    center = xfit.mean(0)
    scale = xfit.std(0).clamp_min(0.01)
    xfit = (xfit - center) / scale
    xtest = (x[test] - center) / scale
    yfit = y[fit]
    counts = yfit.sum(0)
    weight = ((len(yfit) - counts) / counts.clamp_min(1)).sqrt().clamp(1, 8)
    head = make_head(xfit.shape[1], hidden)
    with torch.no_grad():
        # 用当前训练折的加权基准率初始化偏置，并避免零正例取对数。
        head[-1].bias.copy_(((counts + 0.1) * weight / (len(yfit) - counts + 0.1)).log())
    optim = torch.optim.AdamW(head.parameters(), lr=0.002 if hidden else 0.005, weight_decay=0.02)
    for epoch in range(epochs):
        head.train()
        for perm in torch.randperm(len(yfit)).split(256):
            logits = head(xfit[perm])
            loss = F.binary_cross_entropy_with_logits(logits, yfit[perm], pos_weight=weight)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    with torch.no_grad():
        head.eval()
        prob = head(xtest).sigmoid()
        if not torch.isfinite(prob).all():
            raise ValueError("分类概率包含非有限值")
    if save_to is not None:
        save_head(save_to, variant, hidden, head, center, scale)
    return prob.numpy()


def exact(prob, truth):
    labels = prob >= 0.4
    empty = ~labels.any(axis=1)
    labels[empty, prob[empty].argmax(axis=1)] = True
    return int((labels == truth.numpy()).all(axis=1).sum())


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="下载缺失的官方模型文件并校验")
    parser.add_argument("--variant", choices=FEATURES, default="mean4")
    parser.add_argument("--hidden", type=int, default=256, help="投影维数，0 代表线性分类器")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument(
        "--folds",
        choices=["R", "K0", "K1", "K2", "I0", "I1", "I2"],
        nargs="+",
        default=["R", "K0", "K1", "K2"],
    )
    parser.add_argument("--evaluate-only", action="store_true", help="只显示精确匹配数，不写预测")
    args = parser.parse_args()
    if args.epochs < 1 or args.hidden < 0:
        parser.error("epochs 必须为正，hidden 不能为负")
    OUT.mkdir(exist_ok=True, parents=True)
    check_model(args.download)
    ids, fold, texts, y = load_data()
    # inference_mode 的新建张量需恢复普通模式以供分类头训练。
    features = get_features(texts)
    if features.is_inference():
        features = features.clone()
    print("BGE", REV, args.variant, args.hidden, args.epochs, flush=True)
    for name in args.folds:
        test = fold == (-1 if name == "R" else int(name[1]))
        fit = (fold >= 0) & ~test
        if name.startswith("I"):
            fit, test = test, fit
        predictions = []
        for seed in args.seeds:
            save_to = (
                OUT / f"R-{seed}.safetensors" if name == "R" and not args.evaluate_only else None
            )
            prob = predict(
                features, y, fit, test, seed, args.variant, args.hidden, args.epochs, save_to
            )
            if not args.evaluate_only:
                output = OUT / f"{name}-{seed}.npz"
                with output.with_suffix(".tmp").open("wb") as file:
                    np.savez_compressed(file, id=ids[test], prob=prob)
                output.with_suffix(".tmp").replace(output)
            predictions.append(prob)
            print(f"{name}-{seed} {exact(prob, y[test])}/{test.sum()}", flush=True)
        print(f"{name} 均值融合 {exact(np.mean(predictions, 0), y[test])}/{test.sum()}", flush=True)


if __name__ == "__main__":
    main()
