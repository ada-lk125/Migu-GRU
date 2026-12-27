"""只访问公开模型仓库，锁定版本并核验文件。离线推理不调用下载。"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys, hashlib, json

C = Path.home() / "Library/Caches/migu-probe"
M = {
    "小鹰": ("microsoft/harrier-oss-v1-270m", "31de22b673913c7d658c0f03f792d77c2dcf8ebd"),
    "鹰": ("microsoft/harrier-oss-v1-0.6b", "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"),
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
    idx = json.loads(info.read_bytes())
    assert idx["id"] == repo and idx["sha"] == revision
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
        assert download, str(target)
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
                        assert r.headers["Content-Range"].startswith("bytes " + str(start) + "-")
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


if __name__ == "__main__":
    for kind in sys.argv[1:]:
        print(get(kind, True))
