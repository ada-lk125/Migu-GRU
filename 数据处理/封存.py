"""python -m 数据处理.封存 已复核.jsonl。只接收人工复核、脱敏后的真实日志。

必填 input、target（原路径用换行分隔）、source（唯一匿名日志追溯码）、
session（匿名会话码）、event（匿名同场码，确无同场才填 null）、template
（人工模板组）、类型、reviewed / deidentified / dedup（三项均为 true）。
类型为日常或五类专项。日常池须在看模型结果前随机取得，不可按难度筛选。
dedup 表示已人工排除与旧题的改写、同模板和同场泄漏。自动索引只查规范化重复。
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "数据"
SEED = 42
QUOTA = {"日常": 400, "隐含需求": 20, "近词异需": 20, "视频回合": 20, "多项": 20, "新组合": 20}
LOCK = json.loads((ROOT / "SHA256.json").read_bytes())


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def fingerprint(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    chars = "".join(c for c in normalized if c.isalnum())
    if not chars:
        raise ValueError("题面为空")
    return sha(chars.encode())


def tags(r):
    """选中组内所有成员的指纹均被保留，日后入训前须检查这些交集。"""
    keys = {fingerprint(r["input"])}
    for field in ("source", "session", "event", "template"):
        value = r[field]
        if field == "event" and value is None:
            continue
        if not isinstance(value, str) or value.strip().casefold() in {
            "",
            "-",
            "unknown",
            "null",
            "none",
            "n/a",
            "未知",
            "无",
        }:
            raise ValueError(f"缺少有效的 {field}")
        keys.add(sha((field + "\0" + value.strip()).encode()))
    return keys


def groups(rows):
    """题面、会话、同场或模板相同即合并，跨字段的传递关系也合并。"""
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        for key in tags(row):
            parent[root(i)] = root(first.setdefault(key, i))
    result = defaultdict(list)
    for i, row in enumerate(rows):
        result[root(i)].append(row)
    return list(result.values())


def select(rows, excluded, rng):
    # 每组最多取一题。若某组可入多个层，允许重排，避免贪心占用导致虚假缺口。
    choices = defaultdict(list)
    allowed = []
    for block in groups(rows):
        if any(tags(r) & excluded for r in block):
            continue
        rng.shuffle(block)
        allowed.append(block)
        for kind, row in {r["类型"]: r for r in block}.items():
            choices[kind].append((len(allowed) - 1, row))
    for pool in choices.values():
        rng.shuffle(pool)
    picked = {}

    def assign(kind, seen):
        if kind in seen:
            return False
        seen.add(kind)
        for i, row in choices[kind]:
            if i not in picked or assign(picked[i]["类型"], seen):
                picked[i] = row
                return True
        return False

    for kind, n in QUOTA.items():
        for _ in range(n):
            if not assign(kind, set()):
                break
    counts = Counter(r["类型"] for r in picked.values())
    if counts != QUOTA:
        gaps = {k: n - counts[k] for k, n in QUOTA.items() if counts[k] < n}
        raise ValueError(f"可用组 {len(allowed)}，可抽 {len(picked)}/500，缺口 {gaps}，未写出")
    selected = list(picked.items())
    rng.shuffle(selected)
    return [(row, set().union(*(tags(r) for r in allowed[i]))) for i, row in selected]


def parse(blob):
    return [json.loads(line) for line in blob.splitlines() if line.strip()]


def load_data():
    blobs = {}
    for name in ("训练集.jsonl", "开发集.jsonl", "测试题.jsonl", "参考答案.jsonl", "排重.json.gz", "维度目录.json"):
        blob = (DATA / name).read_bytes()
        if sha(blob) != LOCK["数据/" + name]:
            raise ValueError(f"正式文件校验失败 {name}")
        blobs[name] = blob
    return blobs


def catalog(data):
    return [r["path"] for r in json.loads(data["维度目录.json"])["normalized_endpoint_paths"]]


def exclusions(data):
    blocked = set(json.loads(gzip.decompress(data["排重.json.gz"])))
    for name in ("训练集.jsonl", "开发集.jsonl", "测试题.jsonl", "参考答案.jsonl"):
        for row in parse(data[name]):
            if "input" in row:
                blocked.add(fingerprint(row["input"]))
            for field in ("template", "source", "event", "session"):
                if row.get(field):
                    blocked.add(sha((field + "\0" + str(row[field]).strip()).encode()))
    return blocked


def seal(source, folder=ROOT / "data/封存"):
    inputs = load_data()
    hashes = {"数据/" + name: sha(blob) for name, blob in inputs.items()}
    excluded = exclusions(inputs)
    train, dev = (parse(inputs[name]) for name in ("训练集.jsonl", "开发集.jsonl"))
    paths = catalog(inputs)
    known = {frozenset(r["target"].splitlines()) for r in train + dev}
    seen_paths = {p for r in train for p in r["target"].splitlines()}
    raw = Path(source).read_bytes()
    rows = parse(raw)
    sources = set()
    for i, r in enumerate(rows, 1):
        if any(r.get(k) is not True for k in ("reviewed", "deidentified", "dedup")):
            raise ValueError(f"第 {i} 条未确认复核、脱敏或旧题排重")
        tags(r)
        if r["source"].strip() in sources or r["类型"] not in QUOTA:
            raise ValueError(f"第 {i} 条来源重复或类型无效")
        sources.add(r["source"].strip())
        labels = r["target"].splitlines()
        chosen = set(labels)
        if not labels or len(chosen) != len(labels) or not chosen.issubset(paths):
            raise ValueError(f"第 {i} 条标签无效")
        if r["类型"] in ("多项", "新组合") and len(chosen) < 2:
            raise ValueError(f"第 {i} 条须有多个标签")
        if r["类型"] == "新组合" and (
            not chosen <= seen_paths or any(chosen <= old for old in known)
        ):
            raise ValueError(f"第 {i} 条不满足已见路径的新组合条件")
        r["target"] = "\n".join(sorted(labels, key=paths.index))

    rows.sort(key=lambda r: r["source"])
    selected = select(rows, excluded, random.Random(SEED))
    questions, answers, reserved = [], [], set()
    for i, (row, keys) in enumerate(selected, 1):
        uid = f"T{i:03d}"
        group = sha("".join(sorted(keys)).encode())
        kind = row["类型"]
        questions.append(
            dict(
                id=uid,
                input=row["input"],
                group=group,
                类型=kind,
                source=row["source"],
                分层="随机" if kind == "日常" else "专项",
            )
        )
        answers.append(dict(id=uid, target=row["target"]))
        reserved.update(keys)
    files = {}
    for name, records in (("测试题.jsonl", questions), ("测试答案.jsonl", answers)):
        files[name] = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
        hashes[name] = sha(files[name])
    lock = dict(
        seed=SEED,
        sha256=hashes,
        候选哈希=sha(raw),
        训练数=len(train),
        开发数=len(dev),
        配额=QUOTA,
        禁回训哈希=sorted(reserved),
    )
    files["封存.json"] = (json.dumps(lock, ensure_ascii=False, indent=2) + "\n").encode()
    folder.mkdir(exist_ok=True, parents=True, mode=0o700)
    if any((folder / name).exists() for name in files):
        raise FileExistsError("封存文件已存在，拒绝覆盖")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for name, blob in files.items():
            (Path(tmp) / name).write_bytes(blob)
        for name in files:  # 硬链接拒绝覆盖，最后发布封存清单。
            os.link(Path(tmp) / name, folder / name)
    return hashes


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    try:
        print(seal(p.parse_args().source))
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        p.error(str(exc))
