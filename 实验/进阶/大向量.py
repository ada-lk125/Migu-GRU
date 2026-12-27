"""比较两个相同宽度的公开句向量模型。按模型说明给分类指令，读取最后的有效标记。"""

import time, sys, hashlib
import numpy as np
from .共用 import WORK, OUT, dev, base, extra, txt, dump, js, sha
from .本地问答 import NEW
from .公开权重 import get

PROMPT = "Instruct: Group sports questions by the exact information sources required to answer them, ignoring the names of teams and athletes.\nQuery: "


class Emb:
    def __init__(self, key, device="gpu"):
        import mlx.core as mx
        from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model
        from transformers import AutoTokenizer

        mx.set_default_device(mx.gpu if device == "gpu" else mx.cpu)
        mx.set_cache_limit(100 * 2**20)
        loc = get(key)
        self.t = AutoTokenizer.from_pretrained(loc, local_files_only=True, trust_remote_code=False)
        cfg = js(loc / "config.json")
        assert cfg["model_type"] == "qwen3" and not cfg.get("use_sliding_window")
        self.net = Qwen3Model(ModelArgs.from_dict(cfg))
        self.net.load_weights(str(loc / "model.safetensors"), strict=True)
        self.net.eval()
        mx.eval(self.net.parameters())
        self.mx = mx
        self.key = key

    def encode(self, texts, batch=24, skip=False):
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache
        from .语境 import fork

        mx = self.mx
        prefix = self.t.encode(PROMPT, add_special_tokens=False)[:-2]
        toks = self.t([PROMPT + s for s in texts], truncation=True, max_length=160, padding=False)[
            "input_ids"
        ]
        offset = 0 if skip else len(prefix)
        assert all(z[: len(prefix)] == prefix and len(z) > offset for z in toks)
        if not skip:
            cache = [KVCache() for _ in self.net.layers]
            self.net(mx.array([prefix]), cache=cache)
            mx.eval([c.state for c in cache])
        order = sorted(range(len(texts)), key=lambda i: len(toks[i]))
        result = np.empty((len(texts), 3, 1024), np.float16)
        t = time.monotonic()
        for b in range(0, len(order), batch):
            pos = order[b : b + batch]
            width = max(len(toks[i]) - offset for i in pos)
            n = len(pos)
            x = mx.array([toks[i][offset:] + [0] * (width + offset - len(toks[i])) for i in pos])
            entries = [None for _ in self.net.layers] if skip else fork(cache, n, mx)
            h = self.net.embed_tokens(x)
            attention = create_attention_mask(h, entries[0])
            ids = mx.arange(n)
            last = mx.array([len(toks[i]) - offset - 1 for i in pos])
            active = []
            for j, (layer, k) in enumerate(zip(self.net.layers, entries), 1):
                h = layer(h, attention, k)
                if j in (14, 21):
                    active.append(h[ids, last].astype(mx.float32))
            active.insert(0, self.net.norm(h)[ids, last].astype(mx.float32))
            X = mx.stack(active, axis=1)
            X = X / mx.linalg.norm(X, axis=-1, keepdims=True)
            vec = np.asarray(X)
            if not np.isfinite(vec).all():
                raise ValueError("编码异常")
            result[pos] = vec
            if b % (batch * 32) == 0 or b + batch >= len(order):
                print(
                    self.key,
                    b + n,
                    len(order),
                    round(time.monotonic() - t, 2),
                    mx.get_peak_memory() // 2**20,
                    flush=True,
                )
        return result


def file(key, rows):
    check = hashlib.sha256((PROMPT + "\0".join(txt(rows))).encode()).hexdigest()
    return WORK / f"深层_{key}_{check[:14]}.npy"


def full(key, device, repeat=True):
    rows = base() + dev() + extra()
    dest = file(key, rows)
    if dest.exists():
        return
    m = Emb(key, device)
    questions = txt(dev())[:8]
    if repeat:
        p = m.encode(questions, 8)
        z = m.encode(questions, 4, True)
        v = (p.astype("float32") * z.astype("float32")).sum(-1)
        print("前缀和独立编码", key, v.min(), v[:, 0].min(), flush=True)
        assert v[:, 0].min() > 0.99 and v.min() > 0.985
    t = time.monotonic()
    a = m.encode(txt(rows))
    temp = dest.with_suffix(".partial.npy")
    np.save(temp, a)
    temp.replace(dest)
    dump(
        OUT / f"{key}特征.json",
        dict(
            键=key,
            层=[28, 14, 21],
            设备=device,
            省略公共前缀一致性=float(v.min()) if repeat else None,
            本地用时=round(time.monotonic() - t, 2),
            文件=dest.name,
            sha256=sha(dest),
        ),
    )


def stored(key):
    import torch

    return torch.from_numpy(np.load(file(key, base() + dev() + extra()))).float()


def heads(key):
    from .向量学习 import run, SEEDS
    import torch

    torch.set_num_threads(1)
    X = stored(key)
    for mode in ("0", "1", "2", "02"):
        name = "joint" if mode == "02" else "lse"
        run(key, mode, name, -1, SEEDS, "审", X)


def encode(key, texts, device="gpu"):
    import torch

    model = Emb(key, device)
    out = torch.from_numpy(model.encode(texts)).float()
    del model
    return out


if __name__ == "__main__":
    for arg in sys.argv[2:]:
        action = sys.argv[1]
        if action == "学":
            heads(arg)
        elif action == "试":
            m = Emb(arg, "cpu")
            q = txt(dev())[:32]
            x = m.encode(q, 16)
            z = m.encode(q[:8], 4, True)
            print("CPU核对", float((x[:8].astype("float32") * z.astype("float32")).sum(-1).min()))
        else:
            full(arg, action)
