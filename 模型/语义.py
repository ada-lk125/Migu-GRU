"""只访问公开模型仓库，锁定版本并核验文件。离线推理不调用下载。"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import torch
from torch.nn import functional as F

C = Path.home() / "Library/Caches/migu-probe"
M = {
    "小鹰": ("microsoft/harrier-oss-v1-270m", "31de22b673913c7d658c0f03f792d77c2dcf8ebd"),
    "千问": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
}


def check(p, f):
    if not p.exists() or p.stat().st_size != f["size"]:
        return False
    h = hashlib.sha256() if "lfs" in f else hashlib.sha1(f"blob {f['size']}\0".encode())
    with p.open("rb") as fp:
        for part in iter(lambda: fp.read(2**20), b""):
            h.update(part)
    return h.hexdigest() == (f["lfs"]["sha256"] if "lfs" in f else f["blobId"])


def get(kind, download=False):
    repo, revision = M[kind]
    dest = C / repo.split("/")[-1]
    dest.mkdir(exist_ok=True, parents=True)
    info = dest.with_suffix(dest.suffix + ".index")
    if not info.exists() and download:
        import requests

        r = requests.get(
            f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true", timeout=25
        )
        r.raise_for_status()
        info.write_bytes(r.content)
    if not info.exists():
        raise FileNotFoundError("请先运行 python -m 模型.语义")
    idx = json.loads(info.read_bytes())
    if idx["id"] != repo or idx["sha"] != revision:
        raise ValueError("编码器版本不符")
    files = [
        f
        for f in idx["siblings"]
        if f["rfilename"]
        in (
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "merges.txt",
            "vocab.json",
        )
    ]

    def one(f):
        k = f["rfilename"]
        target = dest / k
        if check(target, f):
            return
        if not download:
            raise ValueError(f"{target} 缺失或校验失败，请运行 python -m 模型.语义")
        import requests

        tmp = dest / (k + ".partial")
        for i in range(5):
            start = tmp.stat().st_size if tmp.exists() else 0
            ref = [revision, "main"][i % 2]
            url = f"https://huggingface.co/{repo}/resolve/{ref}/{k}"
            try:
                with requests.get(
                    url,
                    stream=True,
                    timeout=(10, 60),
                    headers={"Range": f"bytes={start}-"} if start and start < f["size"] else {},
                ) as r:
                    if r.status_code not in (200, 206):
                        print(k, r.status_code)
                        continue
                    if r.status_code == 206:
                        if not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                            raise ValueError("分段下载错位")
                    with tmp.open("ab" if r.status_code == 206 else "wb") as o:
                        for buf in r.iter_content(2**20):
                            o.write(buf)
                if check(tmp, f):
                    tmp.replace(target)
                    print(kind, k, f["size"], flush=True)
                    return
            except Exception as e:
                print(k, type(e).__name__, flush=True)
        raise RuntimeError(k)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, files))
    return dest


INSTRUCT = "Instruct: Identify all sports data needed to answer this question. Group questions by requested information regardless of team names and sport.\nQuery: "


@lru_cache(maxsize=2)
def encoder(kind):
    from transformers import AutoModel, AutoTokenizer

    path = get(kind)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    net, info = AutoModel.from_pretrained(
        path, local_files_only=True, output_loading_info=True, attn_implementation="eager",
        dtype=torch.float32, use_safetensors=True,
    )
    if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"{kind} 权重不完整")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    net.to("mps").eval().requires_grad_(False)
    if kind == "千问":
        net.half()
    return tok, net


@torch.inference_mode()
def embed(kind, texts, batch):
    tok, net = encoder(kind)
    out = torch.empty((len(texts), net.config.hidden_size))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), batch):
        idx = order[start:start + batch]
        data = tok(
            [INSTRUCT + texts[i] for i in idx], padding=True, pad_to_multiple_of=8,
            max_length=128, truncation=True, return_tensors="pt", return_token_type_ids=False,
        ).to(net.device)
        # 原模型只用末层最后一个有效词元，保留原训练的半精度往返。
        last = data["attention_mask"].sum(1).long() - 1
        h = net(**data).last_hidden_state
        f = F.normalize(h[torch.arange(len(idx), device=net.device), last].float(), dim=-1)
        out[idx] = f.cpu().half().float()
    if not out.isfinite().all():
        raise ValueError(f"{kind} 出现非有限向量")
    return out


def vectors(texts):
    if not torch.backends.mps.is_available():
        raise RuntimeError("双读模型需 Apple MPS。只复核已有结果可用 python 评测.py --复算")
    return torch.cat([embed("小鹰", texts, 64), embed("千问", texts, 32)], dim=1)


if __name__ == "__main__":
    for name in M:
        print(get(name, True))
