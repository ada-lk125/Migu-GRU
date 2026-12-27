"""同条件比较两版数据。先设环境变量 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1。
运行 python -m 实验.多选 train，然后运行 python -m 实验.多选 score。
每个训练折的词表和正类权重均只来自该折的训练部分。评分和推理不依赖历史 Git 对象。
"""
import argparse
import csv
import hashlib
import io
import json
import random
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

from GRU.训练 import BASE, DEV, ROOT, SEEDS, PATHS, read, ids, sha, train
from GRU.路径 import Attention
from GRU.预处理 import clean, encode
from 数据封存 import fingerprint

OUT = ROOT / "结果/多选"
OLD = "739b1d6:最终训练集.jsonl"
EPOCHS = 12
HELD = 0
CALIBRATION_SEED = 42
PLAN = {
    "优先级": ["开发集全对题数", "开发集多项全对题数", "开发集单项误加更少", "配置顺序靠前"],
    "候选顺序": ["原版", "现版"],
    "模型顺序": ["B", "M", "BM"],
    "解码顺序": ["固定0.4", "折外校准0.5", "折外校准0.35"],
    "选模单位": "每个候选固定三种子均值，单种子只报告波动，BM为两模型等权均值。",
    "校准": "训练折1与2拟合底层模型，用未参与训练的第0折拟合共享校准器。开发集仅对冻结候选评分。",
    "范围调整": "原计划轮换三折。因并发耗时，在评分前收窄为独立第0折，校准底模只用种子42。全量三种子、候选和优先级保持不变。",
    "校准底模种子": CALIBRATION_SEED,
    "折外汇报": "只报告未校准的折外结果，校准器拟合样本不作为独立验证。",
    "折分": "沿用现版fold，原版独有项按规范化指纹取模3。两版均排除隔离ID。",
    "参数": {"种子": list(SEEDS), "轮": EPOCHS, "批": 128, "AdamW学习率": 0.003,
           "B": "GRU.训练.train，双向路径注意力，正例权重BCE",
           "M": "同B骨干，负项损失乘预测概率，正项权重沿用B，多路径样本权重2，3%字替换为未知字，额外预测1、2、3+条，辅助交叉熵权重0.08"},
}


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def inputs():
    blob = subprocess.check_output(["git", "show", OLD], cwd=ROOT)
    old = [json.loads(line) for line in blob.splitlines() if line.strip()]
    new = read(BASE)
    dev = read(DEV)
    with (ROOT / "数据/隔离.csv").open(encoding="utf-8-sig", newline="") as f:
        isolated = {r["原始ID"] for r in csv.DictReader(f)}
    assert (len(old), len(new), len(dev), len(isolated)) == (10123, 9896, 101, 7)
    folds = {fingerprint(r["input"]): r["fold"] for r in new}
    for r in old:
        key = fingerprint(r["input"])
        r["fold"] = folds.get(key, int(key, 16) % 3)
    dev_keys = {fingerprint(r["input"]) for r in dev}
    versions = {}
    audit = {"来源": OLD, "原版SHA256": hashlib.sha256(blob).hexdigest(),
             "现版SHA256": sha(BASE), "开发SHA256": sha(DEV), "隔离SHA256": sha(ROOT / "数据/隔离.csv")}
    for version, rows in zip(PLAN["候选顺序"], [old, new]):
        found = {r["id"] for r in rows} & isolated
        rows = [r for r in rows if r["id"] not in isolated]
        assert len(rows) == len({r["id"] for r in rows})
        keys = {fingerprint(r["input"]) for r in rows}
        assert len(keys) == len(rows) and not keys & dev_keys
        assert all(len(set(ids(r))) == len(ids(r)) > 0 for r in rows)
        versions[version] = rows
        audit[version] = dict(剔除=sorted(found), 清单未出现=sorted(isolated - found), 入训=len(rows),
                              折数分布=[sum(r["fold"] == f for r in rows) for f in range(3)])
    left, right = ({r["id"]: r for r in rows} for rows in versions.values())
    both = left.keys() & right.keys()
    assert all(left[i]["input"] == right[i]["input"] for i in both)
    audit["剔除后差异"] = dict(共有=len(both), 原版独有=len(left) - len(both), 现版独有=len(right) - len(both),
                            共有路径集合不同=sum(ids(left[i]) != ids(right[i]) for i in both))
    return versions, audit


class Multi(Attention):
    def __init__(self, n):
        super().__init__(n, "B")
        self.count = nn.Linear(128, 3)

    def forward(self, questions):
        x = pad_sequence(questions, batch_first=True)
        if self.training:
            x = x.masked_fill(x.ne(0) & (torch.rand(x.shape) < 0.03), 1)
        packed = pack_padded_sequence(self.embedding(x), [len(q) for q in questions],
                                      batch_first=True, enforce_sorted=False)
        seq, h = self.encoder(packed)
        states, _ = pad_packed_sequence(seq, batch_first=True)
        final = h.transpose(0, 1).flatten(1)
        scores = self.query(states).transpose(1, 2).masked_fill(x[:, None, :].eq(0), -torch.inf)
        context = scores.softmax(-1) @ states
        return self.head(final) + (context * self.extra).sum(-1), self.count(final)


def train_multi(rows, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    v = {c: i + 2 for i, c in enumerate(sorted(set("".join(clean(r["input"]) for r in rows))))}
    qs = [encode(r["input"], v) for r in rows]
    y = torch.zeros(len(rows), len(PATHS))
    for i, r in enumerate(rows):
        y[i, ids(r)] = 1
    n = y.sum(0)
    w = ((len(rows) - n) / n.clamp_min(1)).sqrt().clamp(1, 8)
    count = y.sum(1).long().clamp_max(3) - 1
    net = Multi(len(v) + 2)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(EPOCHS):
        ix = list(range(len(rows)))
        rng.shuffle(ix)
        ix.sort(key=lambda i: len(qs[i]) // 6)
        batches = [ix[i:i + 128] for i in range(0, len(ix), 128)]
        rng.shuffle(batches)
        for ix in batches:
            opt.zero_grad()
            z, c = net([qs[i] for i in ix])
            t = y[ix]
            raw = F.binary_cross_entropy_with_logits(z, t, pos_weight=w, reduction="none")
            loss = (raw * torch.where(t.bool(), 1., z.sigmoid())).mean(1)
            loss = loss + 0.08 * F.cross_entropy(c, count[ix], reduction="none")
            (loss * (1 + count[ix].gt(0).float())).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3, error_if_nonfinite=True)
            opt.step()
    return net.eval(), v


@torch.inference_mode()
def outputs(net, v, texts):
    q = [encode(t, v) for t in texts]
    blocks = []
    for j in range(0, len(q), 128):
        z = net(q[j:j + 128])
        if isinstance(z, tuple):
            p = torch.cat([z[0].sigmoid(), z[1].softmax(1)], 1)
        else:
            p = z.sigmoid()
        blocks.append(p.numpy())
    return np.concatenate(blocks)


def run(job):
    torch.set_num_threads(1)
    version, kind, seed, rows, fold = job
    start = time.monotonic()
    stem = OUT / f"{version}-{kind}-{seed}-{fold}"
    tr = [r for r in rows if r["fold"] != fold]
    val = read(DEV) if fold == "R" else [r for r in rows if r["fold"] == fold]
    net, v = train(tr, "B", seed, EPOCHS)[:2] if kind == "B" else train_multi(tr, seed)
    if fold == "R":
        torch.save(dict(v=v, kind=kind, seed=seed, paths=PATHS, state=net.state_dict()),
                   stem.with_suffix(".pt"))
    p = outputs(net, v, [r["input"] for r in val])
    assert np.isfinite(p).all()
    np.savez_compressed(stem.with_suffix(".npz"), id=[r["id"] for r in val],
                        p=p, n=len(tr), seconds=time.monotonic() - start)
    print(stem.name, len(tr), len(val), round(time.monotonic() - start, 1), flush=True)


def training(resume=False):
    OUT.mkdir(exist_ok=True)
    versions, audit = inputs()
    preset = dict(规则=PLAN, 数据=audit, torch=torch.__version__, numpy=np.__version__)
    if resume:
        assert json.loads((OUT / "预设.json").read_text()) == preset
    write("预设.json", preset)
    for version, rows in versions.items():
        write(f"{version}-标签.json", [[r["id"], r["fold"], ids(r)] for r in rows])
    jobs = []
    for f, seeds in [("R", SEEDS), (HELD, [CALIBRATION_SEED])]:
        for k in ("B", "M"):
            for s in seeds:
                for v in versions:
                    stem = OUT / f"{v}-{k}-{s}-{f}"
                    if resume and stem.with_suffix(".npz").is_file() and (
                            f != "R" or stem.with_suffix(".pt").is_file()):
                        with np.load(stem.with_suffix(".npz")) as d:
                            assert np.isfinite(d["p"]).all()
                        continue
                    jobs.append((v, k, s, versions[v], f))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, jobs))
    pack_scores()


def pack_scores():
    """归档训练输出，保留各折编号、路径与概率，供 score 离线复核。"""
    names = []
    for v in PLAN["候选顺序"]:
        names.append(f"{v}-标签.json")
        for k in ("B", "M"):
            names.extend(f"{v}-{k}-{s}-R.npz" for s in SEEDS)
            names.append(f"{v}-{k}-{CALIBRATION_SEED}-{HELD}.npz")
    tmp = OUT / "复核.tmp"
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for name in names:
            z.write(OUT / name, name)
    with ZipFile(tmp) as z:
        assert all(z.read(name) == (OUT / name).read_bytes() for name in names)
    tmp.replace(OUT / "复核.zip")
    for name in names:
        (OUT / name).unlink()


def labels(targets):
    y = np.zeros((len(targets), len(PATHS)), dtype=bool)
    for i, row in enumerate(targets):
        y[i, row] = True
    return y


def metrics(y, p):
    multi = y.sum(1) > 1
    exact = np.all(p == y, axis=1)
    size = (y.sum(0) + p.sum(0)).astype(float)
    tp = (y & p).sum(0)
    nz = size > 0
    return dict(全对=int(exact.sum()), 总题=len(y), 全对率=float(exact.mean()),
                多项全对=int((multi & exact).sum()), 多项题=int(multi.sum()),
                多项漏选题=int((multi & (y & ~p).any(1)).sum()), 单项题=int((~multi).sum()),
                单项误加题=int((~multi & (p.sum(1) > 1)).sum()),
                漏路径=int((y & ~p).sum()), 多路径=int((p & ~y).sum()),
                微F1=float(2 * tp.sum() / size.sum()), 宏F1=float((2 * tp[nz] / size[nz]).mean()))


def paired(predictions, dev):
    """逐题对照固定阈值的主效应。模型M有多处同时改变，只估计其整体效果。"""
    gold = [set(r["target"].splitlines()) for r in dev]
    right = {k: np.array([set(p) == g for p, g in zip(ps, gold)])
             for k, ps in predictions.items()}
    changes = []
    comparisons = [("原版-B", "现版-B"), ("原版-M", "现版-M"),
                   ("原版-B", "原版-M"), ("现版-B", "现版-M")]
    for a, b in comparisons:
        before, after = right[a + "-固定0.4"], right[b + "-固定0.4"]
        changes.append(dict(参照=a, 比较=b, 改对=int((~before & after).sum()),
                            改错=int((before & ~after).sum()), 净增=int(after.sum() - before.sum())))
    return changes


def features(blocks):
    """同一个校准器逐路径共享，特征只用本题的输出，不读文本、ID、答案或批统计。"""
    paths = [b[:, :len(PATHS)] for b in blocks]
    p = np.mean(paths, axis=0)
    order = np.partition(p, -5, axis=1)[:, -5:]
    keep = p >= order[:, :1]
    rows, cols = np.where(keep)
    x = []
    top = cols == p.argmax(1)[rows]
    for b in blocks:
        s = b[:, :len(PATHS)]
        prob = s[rows, cols]
        odds = np.log(np.clip(prob, 1e-6, 1) / np.clip(1 - prob, 1e-6, 1))
        # partition 只保证分界处正确，后三个值还需要排序。
        high = np.sort(np.partition(s, -3, axis=1)[:, -3:], axis=1)[rows]
        x.extend([prob, np.clip(odds, -10, 10) / 5, *high.T,
                  prob == high[:, -1], prob >= high[:, -2], prob * high[:, -1]])
        if b.shape[1] > len(PATHS):
            many, three = 1 - b[rows, -3], b[rows, -1]
            x.extend([many, three, many * top, many * prob])
    # 正则化路径截距。没有观测的路径使用共享项。
    onehot = np.eye(len(PATHS), dtype=np.float32)[cols] * 0.5
    x = np.concatenate([np.stack(x, axis=1).astype(np.float32), onehot], axis=1)
    return p, keep, x


def calibrated(blocks, calibration):
    p, keep, x = features(blocks)
    w = np.asarray(calibration["w"], dtype=np.float32)
    z = np.einsum("ij,j->i", x, w, optimize=False) + calibration["b"]
    if not np.isfinite(z).all():
        raise ArithmeticError("校准结果含非有限数值")
    result = np.zeros_like(p)
    result[keep] = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
    return result


def decode(blocks, cutoff=0.4, calibration=None):
    if calibration is None:
        p = np.mean([b[:, :len(PATHS)] for b in blocks], axis=0)
    else:
        p = calibrated(blocks, calibration)
    mask = p >= cutoff
    none = np.flatnonzero(~mask.any(1))
    mask[none, p[none].argmax(1)] = True
    return mask


def to_paths(mask):
    return [[PATHS[i] for i in np.flatnonzero(row)] for row in mask]


def make():
    """读已选权重，返回接收问题列表、输出每题完整路径列表的函数。"""
    config = json.loads((OUT / "选择.json").read_text())
    groups = []
    for kind in config["模型"]:
        group = []
        for seed in SEEDS:
            name = f'{config["数据"]}-{kind}-{seed}-R.pt'
            file = OUT / name
            if sha(file) != config["权重"][name]:
                raise ValueError("权重校验失败 " + name)
            raw = torch.load(file, map_location="cpu", weights_only=True)
            assert raw["paths"] == PATHS and raw["kind"] == kind and raw["seed"] == seed
            n = len(raw["v"]) + 2
            net = Multi(n) if kind == "M" else Attention(n, "B")
            net.load_state_dict(raw["state"])
            group.append((net.eval(), raw["v"]))
        groups.append(group)

    def predict(texts: list[str]) -> list[list[str]]:
        if not texts:
            return []
        blocks = [np.mean([outputs(net, v, texts) for net, v in group], axis=0)
                  for group in groups]
        return to_paths(decode(blocks, config["阈值"], config["校准"]))

    return predict


def array(version, kind, seed, fold, rows, n):
    with ZipFile(OUT / "复核.zip") as z:
        saved = io.BytesIO(z.read(f"{version}-{kind}-{seed}-{fold}.npz"))
    with np.load(saved, allow_pickle=False) as f:
        assert n == int(f["n"]) and f["id"].tolist() == rows
        return f["p"]


def score():
    from GRU.融合 import fit

    torch.set_num_threads(1)
    preset = json.loads((OUT / "预设.json").read_text())
    assert preset["规则"] == PLAN and sha(DEV) == preset["数据"]["开发SHA256"]
    dev = read(DEV)
    truth = labels([ids(r) for r in dev])
    candidates = []
    predictions = {}
    settings = []
    per_seed = []
    for version in PLAN["候选顺序"]:
        with ZipFile(OUT / "复核.zip") as z:
            trained = json.loads(z.read(f"{version}-标签.json"))
        keys = [idx for idx, fold, _ in trained if fold == HELD]
        held = labels([y for _, fold, y in trained if fold == HELD])
        all_blocks = {}
        for kind in ("B", "M"):
            records = [array(version, kind, seed, "R", [r["id"] for r in dev], len(trained))
                       for seed in SEEDS]
            for seed, a in zip(SEEDS, records):
                item = dict(数据=version, 模型=kind, 种子=seed, 开发=metrics(truth, decode([a])))
                per_seed.append(item)
            b = array(version, kind, CALIBRATION_SEED, HELD, keys, len(trained) - len(keys))
            all_blocks[kind] = np.mean(records, axis=0), b
        for model in PLAN["模型顺序"]:
            full = [all_blocks[k][0] for k in model]
            oof = [all_blocks[k][1] for k in model]
            raw_held = metrics(held, decode(oof))
            _, keep, x = features(oof)
            w, b = fit(x, held[keep])
            assert np.isfinite(w).all() and np.isfinite(b)
            calib = dict(w=w.tolist(), b=b)
            for method, cutoff in zip(PLAN["解码顺序"], [0.4, 0.5, 0.35]):
                setting = dict(数据=version, 模型=model, 解码=method, 阈值=cutoff,
                               校准=calib if cutoff != 0.4 else None)
                pred = decode(full, cutoff, setting["校准"])
                key = "-".join([version, model, method])
                item = dict(候选=key, 开发=metrics(truth, pred))
                if cutoff == 0.4:
                    item["折外单种子42"] = raw_held
                candidates.append(item)
                predictions[key] = to_paths(pred)
                settings.append(setting)
                print(key, item["开发"]["全对"], item["开发"]["多项全对"],
                      item["开发"]["单项误加题"], flush=True)

    def rank(item):
        r = item["开发"]
        return r["全对"], r["多项全对"], -r["单项误加题"]

    winner = max(range(len(candidates)), key=lambda i: rank(candidates[i]))
    chosen = candidates[winner]
    config = settings[winner]
    weights = [f'{config["数据"]}-{kind}-{seed}-R.pt' for kind in config["模型"] for seed in SEEDS]
    config.update(开发=chosen["开发"], 校准留出折=HELD, 校准底模种子=CALIBRATION_SEED,
                  权重={k: sha(OUT / k) for k in weights})
    write("选择.json", config)
    predict = make()
    actual = predict([r["input"] for r in dev])
    assert actual == predictions[chosen["候选"]] and predict([]) == []
    assert predict([r["input"] for r in dev[:5]]) == actual[:5]
    write("开发对照.json", dict(编号=[r["id"] for r in dev], 路径=predictions))
    write("开发结果.json", dict(折外范围=HELD, 优胜=chosen["候选"], 三种子概率均值=candidates,
                           固定阈值配对=paired(predictions, dev), 单种子固定阈值04=per_seed,
                           重新载入核对=len(actual)))
    print("已核验", chosen, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "score"])
    parser.add_argument("--resume", action="store_true", help="核对预设后复用已完成的训练")
    args = parser.parse_args()
    if args.action == "train":
        training(args.resume)
    else:
        score()
