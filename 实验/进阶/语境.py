"""取固定语言模型在读完问题时的内部表示。只训练很小的一层，另存中间向量供复验。"""

from .判读 import Judge, render
from .共用 import WORK, OUT, base, dev, extra, txt, sha, js, dump
import sys, time, hashlib
import numpy as np

# 固定短提示，原话永远按 JSON 字符串提供。查询都在本地进行。
NOTE = "把每条体育问题按回答时需要查的资料归类。留意需要查几类信息、具体需要哪几类。同一需求不因球员、球队名字不同而改变。"


def questions(texts):
    return ["用户问" + render(s) + "。回答需要查" for s in texts]


def groups(n, sz):
    for i in range(0, n, sz):
        yield i, min(n, i + sz)


def fork(entry, batch, mx):
    """为每条问题复制相同的系统前文。只有前文的缓存可以复用，题和答案不复用。"""

    def expand(arr):
        if arr is None:
            return None
        assert arr.shape[0] == 1
        return mx.contiguous(mx.broadcast_to(arr, (batch, *arr.shape[1:]))) if batch > 1 else arr[:]

    return [type(c).from_state([expand(z) for z in c.state], c.meta_state) for c in entry]


def common(model, prompt, messages):
    """系统模板可以共用。取一个与实际批次内容无关的严格边界。"""
    ref = [model.tokens(prompt, msg) for msg in ("", "1", "测", "a")]
    stop = 0
    for group in zip(*ref):
        if len(set(group)) > 1:
            break
        stop += 1
    before = ref[0][: max(stop - 1, 1)]
    cache = model.m.make_cache()
    for i, j in groups(len(before), 256):
        model.update(cache, before[i:j], False)
    # 右边补齐，最后只取每个问题实际结束位置，因果注意力不会看到右边的填充值。
    seqs = []
    for msg in messages:
        tok = model.tokens(prompt, msg)
        assert tok[: len(before)] == before
        seqs.append(tok[len(before) :])
    return cache, seqs


def encode_batch(model, cache, seqs, layers=None):
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    mx = model.mx
    end = mx.array([len(v) - 1 for v in seqs])
    b = len(seqs)
    ix = mx.arange(b)
    w = ((max(map(len, seqs)) + 7) // 8) * 8
    toks = mx.array([seq + [0] * (w - len(seq)) for seq in seqs])
    ca = fork(cache, b, mx)
    model_ = model.lm.model
    if not layers:
        h = model_(toks, cache=ca)[ix, end]
        if hasattr(model, "project"):
            return model.project(h)
        if model.lm.args.tie_word_embeddings:
            z = model_.embed_tokens.as_linear(h)
        else:
            z = model.lm.lm_head(h)
        return z
    h = model_.embed_tokens(toks)
    fm = create_attention_mask(h, ca[model_.fa_idx])
    sm = create_ssm_mask(h, ca[model_.ssm_idx])
    picks = []
    for num, (layer, c) in enumerate(zip(model_.layers, ca), 1):
        h = layer(h, mask=sm if layer.is_linear else fm, cache=c)
        if num in layers:
            z = h[ix, end].astype(mx.float32)
            picks.append(z / (mx.linalg.norm(z, axis=-1, keepdims=True) + 1e-7))
    return mx.stack(picks, axis=1)


def vector(model, texts, batch=8, prompt=NOTE, dest=None):
    t = time.monotonic()
    ca, seqs = common(model, prompt, questions(texts))
    depth = len(model.lm.model.layers)
    layers = [depth // 2, 3 * depth // 4, depth]
    ix = sorted(range(len(texts)), key=lambda i: len(seqs[i]))
    shape = (len(texts), 3, model.lm.args.hidden_size)
    start = 0
    if dest is None:
        table = np.empty(shape, np.float16)
    else:
        tmp = dest.with_suffix(f".b{batch}.tmp.npy")
        mark = tmp.with_suffix(".json")
        key = hashlib.sha256(np.asarray(ix, dtype=np.int64).tobytes()).hexdigest()
        if tmp.exists() and mark.exists():
            progress = js(mark)
            assert progress["order"] == key
            table = np.load(tmp, mmap_mode="r+")
            assert table.shape == shape
            start = progress["done"]
            print("继续提取", start, flush=True)
        else:
            table = np.lib.format.open_memmap(tmp, "w+", np.float16, shape)
    for a, e in groups(len(ix), batch):
        if e <= start:
            continue
        loc = ix[a:e]
        f = encode_batch(model, ca, [seqs[i] for i in loc], layers)
        v = np.asarray(f.astype(model.mx.float32))
        assert np.isfinite(v).all() and np.min(np.linalg.norm(v, axis=-1)) > 0.999
        table[loc] = v
        if a == 0 or e % (32 * batch) == 0 or e == len(ix):
            print("提取", e, len(ix), round(time.monotonic() - t, 1), flush=True)
        if dest is not None and (e % (32 * batch) == 0 or e == len(ix)):
            table.flush()
            dump(mark, dict(done=e, order=key))
    if dest is not None:
        del table
        tmp.replace(dest)
        mark.unlink()
        return
    return table


def check(model, batch=4):
    texts = txt(dev())[:6]
    a = vector(model, texts, batch)
    b = vector(model, texts, 1)
    sim = (a.astype(float) * b).sum(-1)
    print("语境一致性", sim.min(), sim.mean(), flush=True)
    return sim


def cache_file(texts, size):
    return WORK / (
        "语境"
        + str(size)
        + "-"
        + hashlib.sha256(("语境-2" + NOTE + "\0".join(texts)).encode()).hexdigest()[:12]
        + ".npy"
    )


def build(model, size, batch=8):
    # 训练和开发只是共用编码器，每条都独立编码。测试题不经过此入口。
    rows = base() + dev() + extra()
    texts = txt(rows)
    dest = cache_file(texts, size)
    if dest.exists():
        print("使用已有的语境表", dest)
        return
    sim = check(model, batch)
    assert sim.min() > 0.985
    t = time.monotonic()
    vector(model, texts, batch, dest=dest)
    depth = len(model.lm.model.layers)
    info = dict(
        大小=size,
        层=[depth // 2, 3 * depth // 4, depth],
        题面数=len(texts),
        批次=batch,
        秒=round(time.monotonic() - t, 1),
        批次一致性最小=float(sim.min()),
        文件=dest.name,
        sha256=sha(dest),
    )
    dump(OUT / ("语境提取" + str(size) + ".json"), info)


def stored(size):
    import torch

    return torch.from_numpy(np.load(cache_file(txt(base() + dev() + extra()), size))).float()


if __name__ == "__main__":
    size = int(sys.argv[1])
    m = Judge(size)
    build(m, size, int(sys.argv[2]))
