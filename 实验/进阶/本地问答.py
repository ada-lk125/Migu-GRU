"""只下载公开权重。问句不进入 HTTP 请求。磁盘不足时按块校验、只把文字张量读入内存。"""

import hashlib, struct, json, sys, time, shutil, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .共用 import CACHE, js, dump
from .公开权重 import check

FIX = {
    4: (
        "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
        ["5fb9acd0246866381cf8c5c354c6db1019f6498eec4ccb4f5edcc71ffeacb2db"],
    ),
    9: (
        "8b2b98c00a6b4d291155e4890773ca8f769aee53",
        [
            "a68b87558c6ef43f74c2bd63ce7e9092ceddc3101f3def0030774bae5f42aadd",
            "b0a770bf8469c7f3f18756a0e0283f1c1174344a83e059a4e483f6af4907352d",
        ],
    ),
}
NEW = Path.home() / "Library/Caches/migu-200/mlx"
sys.path.insert(0, str(NEW))


class Repository:
    def __init__(self, size):
        import requests

        self.size = size
        rev, dig = FIX[size]
        repo = f"mlx-community/Qwen3.5-{size}B-4bit"
        self.url = f"https://huggingface.co/{repo}/resolve/{rev}/"
        self.folder = CACHE / repo.split("/")[1]
        self.folder.mkdir(parents=True, exist_ok=True)
        idx = Path(str(self.folder) + ".index")
        if not idx.exists():
            r = requests.get(
                f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", timeout=20
            )
            r.raise_for_status()
            idx.write_bytes(r.content)
        m = js(idx)
        assert m["sha"] == rev and m["id"] == repo
        self.files = {z["rfilename"]: z for z in m["siblings"] if "/" not in z["rfilename"]}
        self.shards = sorted(k for k in self.files if k.endswith(".safetensors"))
        assert [self.files[k]["lfs"]["sha256"] for k in self.shards] == dig

    def meta(self):
        import requests

        def one(k):
            p = self.folder / k
            f = self.files[k]
            if check(p, f):
                return
            for _ in range(4):
                try:
                    r = requests.get(self.url + k, timeout=(12, 40))
                    if r.status_code != 200:
                        continue
                    tmp = p.with_suffix(p.suffix + ".tmp")
                    tmp.write_bytes(r.content)
                    if check(tmp, f):
                        tmp.replace(p)
                        return
                except requests.RequestException:
                    pass
            raise RuntimeError(k)

        with ThreadPoolExecutor(2) as pool:
            list(
                pool.map(
                    one, ["config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"]
                )
            )
        cfg = js(self.folder / "config.json")
        assert cfg["model_type"] == "qwen3_5" and "model_file" not in cfg
        return cfg

    def chunk(self, k, lo, hi):
        import requests

        wanted = hi - lo + 1
        blob = bytearray()
        for attempt in range(7):
            offset = lo + len(blob)
            try:
                with requests.get(
                    self.url + k, headers={"Range": f"bytes={offset}-{hi}"}, stream=True, timeout=(12, 45)
                ) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range")
                        != f"bytes {offset}-{hi}/{self.files[k]['size']}"
                    ):
                        print("分块不可用", r.status_code, k, offset, flush=True)
                        continue
                    for b in r.iter_content(2**20):
                        blob.extend(b)
                    if len(blob) == wanted:
                        return blob
            except requests.RequestException as e:
                print("重试下载", type(e).__name__, offset, flush=True)
        raise IOError((k, lo, hi, len(blob)))

    def chunks(self, k):
        # 分块传输，限制在途内存；也支持已校验的本地完整权重。
        p = self.folder / k
        size = self.files[k]["size"]
        stride = 48 * 2**20
        if p.exists() and p.stat().st_size == size:
            with p.open("rb") as f:
                yield from iter(lambda: f.read(stride), b"")
            return
        with ThreadPoolExecutor(3) as pool:
            jobs = {}
            for j in range(0, size, stride):
                for i in range(j, min(size, j + 3 * stride), stride):
                    if i not in jobs:
                        jobs[i] = pool.submit(self.chunk, k, i, min(i + stride, size) - 1)
                yield jobs.pop(j).result()

    def download(self):
        # 可以选择保留在用户级缓存里。校验成功后才使用正式文件名。默认仍可从网络分块读取。
        for k in self.shards:
            meta = self.files[k]
            dest = self.folder / k
            if check(dest, meta):
                continue
            if dest.exists():
                raise ValueError(f"本地权重不吻合，请检查 {dest}")
            partial = dest.with_suffix(".downloading")
            written = partial.stat().st_size if partial.exists() else 0
            if shutil.disk_usage(self.folder).free < 12 * 2**30 + meta["size"] - written:
                raise OSError("磁盘空间偏少，改用流式载入")
            if not written:
                with partial.open("wb") as out:
                    for i, block in enumerate(self.chunks(k)):
                        out.write(block)
                        if i % 12 == 0:
                            print("暂存模型", k, out.tell(), meta["size"], flush=True)
            elif written < meta["size"]:
                with partial.open("ab") as out:
                    for start in range(written, meta["size"], 48 * 2**20):
                        out.write(self.chunk(k, start, min(meta["size"], start + 48 * 2**20) - 1))
            if not check(partial, meta):
                partial.unlink()
                raise ValueError("模型文件完整性校验未通过")
            partial.replace(dest)
            print("通过校验", dest.name, flush=True)

    def tensors(self):
        import mlx.core as mx

        if os.getenv("MIGU_MODEL_CACHE") == "1":
            self.download()
        weights = {}
        for k in self.shards:
            sha = hashlib.sha256()
            pos = 0
            off = 0
            buf = bytearray()
            start = time.monotonic()
            for i, block in enumerate(self.chunks(k)):
                sha.update(block)
                buf.extend(block)
                if i == 0:
                    n = struct.unpack("<Q", buf[:8])[0]
                    assert n < 8000000
                    meta = json.loads(buf[8 : 8 + n])
                    del buf[: 8 + n]
                    items = sorted(
                        ((v["data_offsets"], a, v) for a, v in meta.items() if a != "__metadata__")
                    )
                cursor = 0
                while pos < len(items):
                    (lo, hi), key, v = items[pos]
                    if hi > len(buf) + off:
                        break
                    assert lo == cursor + off
                    if not key.startswith(("vision_tower", "model.visual")):
                        dtype = v["dtype"]
                        z = np.frombuffer(
                            buf,
                            dtype={"BF16": "<u2", "U32": "<u4", "F16": "<f2", "F32": "<f4"}[dtype],
                            count=int(np.prod(v["shape"])),
                            offset=lo - off,
                        )
                        assert z.nbytes == hi - lo
                        x = mx.array(z.copy().reshape(v["shape"]))
                        if dtype == "BF16":
                            x = x.view(mx.bfloat16)
                        del z
                        mx.eval(x)
                        assert key not in weights
                        weights[key] = x
                    cursor = hi - off
                    pos += 1
                if cursor:
                    del buf[:cursor]
                    off += cursor
                if i % 10 == 0:
                    print(k, i, len(weights), round(time.monotonic() - start, 1), flush=True)
            assert not buf and len(items) == pos and sha.hexdigest() == self.files[k]["lfs"]["sha256"]
        return weights


def load(size):
    import mlx.core as mx, mlx.nn as nn
    from mlx_lm.models.qwen3_5 import Model, ModelArgs
    from transformers import AutoTokenizer

    repo = Repository(size)
    cfg = repo.meta()
    tok = AutoTokenizer.from_pretrained(repo.folder, local_files_only=True, trust_remote_code=False)
    mx.set_cache_limit(144 * 2**20)
    params = repo.tensors()
    model = Model(ModelArgs.from_dict(cfg))
    weights = model.sanitize(params)
    q = cfg["quantization"]

    def eligible(n, m):
        return q.get(n, f"{n}.scales" in weights) if hasattr(m, "to_quantized") else False

    nn.quantize(
        model,
        group_size=q["group_size"],
        bits=q["bits"],
        mode=q.get("mode", "affine"),
        class_predicate=eligible,
    )
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    print("已校验载入", size, len(weights), mx.get_active_memory() // 2**20, flush=True)
    return model, tok


if __name__ == "__main__":
    for n in sys.argv[1:]:
        z = Repository(int(n))
        print(z.size, z.meta()["text_config"]["num_hidden_layers"], flush=True)
        print(z.chunk(z.shards[0], 0, 262143)[:8])
