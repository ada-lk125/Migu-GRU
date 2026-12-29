"""目录顺序决定标签编号。载入正式数据和权重前校验字节。"""
import hashlib
import json
import unicodedata
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "数据"
RESULT = ROOT / "结果"
SEEDS = (42, 43, 44)
HASHES = json.loads((ROOT / "SHA256.json").read_bytes())


def checked(file):
    name = file.relative_to(ROOT).as_posix()
    if hashlib.sha256(file.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(f"校验不通过，请检查 {name}")
    return file


def read(file):
    return [json.loads(line) for line in checked(file).read_bytes().splitlines()]


catalog = json.loads(checked(DATA / "维度目录.json").read_bytes())
LABELS = [r["path"] for r in catalog["normalized_endpoint_paths"]]


def clean(text):
    if not isinstance(text, str):
        raise TypeError("input 必须为字符串")
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def encode(text, vocab):
    chars = clean(text)
    if not chars:
        raise ValueError("问题不能为空")
    return torch.tensor([vocab.get(c, 1) for c in chars])
