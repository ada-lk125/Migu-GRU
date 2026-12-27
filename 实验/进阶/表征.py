"""按文本缓存公开编码器的固定特征。模型只用本地加载，切片归一化仅在训练索引上拟合。"""

import hashlib, sys, os, time
from pathlib import Path
import numpy as np
import torch
from .公开权重 import get, M
from .共用 import base, dev, WORK, read, txt, dump, LAB, integer
from torch.nn import functional as F

INSTRUCT = "Instruct: Identify all sports data needed to answer this question. Group questions by requested information regardless of team names and sport.\nQuery: "


def encoder(kind, device="mps"):
    from transformers import AutoModel, AutoTokenizer

    if kind == "bge":
        from GRU.语义 import check_model, load_encoder

        check_model()
        tok, net = load_encoder()
    elif kind == "ibm":
        from 实验.语义新 import check_model, load_encoder

        check_model()
        tok, net = load_encoder()
    else:
        path = get(kind)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        net, info = AutoModel.from_pretrained(
            path,
            local_files_only=True,
            output_loading_info=True,
            attn_implementation="eager",
            dtype=torch.float32,
            use_safetensors=True,
        )
        assert (
            not info.get("missing_keys")
            and not info.get("mismatched_keys")
            and not info.get("error_msgs")
        ), info
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net = net.to(device).eval().requires_grad_(False)
    return tok, net


def programs(kind):
    return ["CLS", "中层", "平均"] if kind in ["bge", "ibm"] else ["末字", "中层", "平均"]


@torch.inference_mode()
def enc(net, tok, texts, kind, instruct=False, batch=64):
    out = torch.empty((len(texts), 3, net.config.hidden_size))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    start = time.monotonic()
    for a in range(0, len(texts), batch):
        ix = order[a : a + batch]
        data = tok(
            [(INSTRUCT if instruct else "") + texts[i] for i in ix],
            padding=True,
            pad_to_multiple_of=8,
            max_length=128,
            truncation=True,
            return_tensors="pt",
            return_token_type_ids=False,
            return_special_tokens_mask=True,
        ).to(net.device)
        mask = data["attention_mask"]
        mid = (mask * (1 - data.pop("special_tokens_mask"))).unsqueeze(-1).float()
        # 末标记向量和中层向量，第三路为末层正文均值。
        h = net(**data, output_hidden_states=True, return_dict=True).hidden_states
        last = mask.sum(1).long() - 1
        loc = last * 0 if kind in ["bge", "ibm"] else last
        pooled = [
            h[j][torch.arange(len(ix), device=net.device), loc] for j in [-1, round(0.65 * (len(h) - 1))]
        ]
        pooled.append((h[-1].float() * mid).sum(1) / mid.sum(1).clamp_min(1))
        f = F.normalize(torch.stack(pooled, 1).float(), dim=-1).cpu()
        if not f.isfinite().all():
            raise ValueError(f"Nonfinite {kind} {a}")
        out[ix] = f
        if len(texts) > 600 and (a // batch % 32 == 0 or a + batch >= len(texts)):
            print(kind, instruct, a + len(ix), len(texts), round(time.monotonic() - start, 1), flush=True)
    return out.numpy()


def digest(texts):
    return hashlib.sha256("\0".join(texts).encode()).hexdigest()


def cached(kind, instruct=False, pool=None):
    if pool is None:
        pool = base() + dev()
    texts = txt(pool)
    file = WORK / (kind + str(int(instruct)) + digest(texts)[:15] + ".npy")
    if file.exists():
        return np.load(file, mmap_mode="r")
    tok, net = encoder(kind)
    # 对齐单题和批次
    n = 16
    sm = enc(net, tok, texts[:n], kind, instruct)
    sm1 = enc(net, tok, texts[:n], kind, instruct, 1)
    cos = (sm * sm1).sum(-1)
    print("batch-check", kind, sm.shape, float(cos.min()), flush=True)
    assert cos.min() > 0.995
    x = enc(net, tok, texts, kind, instruct, 48 if kind in ("鹰", "千问") else 96)
    np.save(file, x.astype("float16"))
    return np.load(file, mmap_mode="r")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for kind in sys.argv[1:]:
        cached(kind.rstrip("+"), kind.endswith("+"))


def allx(key):
    from .共用 import extra

    if key == "ibm":
        from 实验.语义新 import cached_features

        a = cached_features(txt(base() + dev()))
        b = cached_features(txt(extra()))
        x = F.normalize(torch.cat([a, b]), dim=-1).half().float()
    else:
        name = key.rstrip("+")
        p = key.endswith("+")
        x = torch.from_numpy(np.concatenate((cached(name, p), cached(name, p, extra())))).float()
    return x


def textvec(key, texts):
    tok, net = encoder(key.rstrip("+"))
    if key == "ibm":
        from 实验.语义新 import encode

        return F.normalize(encode(texts, tok, net), dim=-1).half().float()
    x = enc(net, tok, texts, key.rstrip("+"), key.endswith("+"))
    return torch.from_numpy(x.astype("float16")).float()
