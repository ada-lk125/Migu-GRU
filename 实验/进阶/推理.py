"""只收原话，按所选设置加载必要的模型。开发复现、封存题与单句入口共享这条路径。"""

import time, sys, gc
from pathlib import Path
import numpy as np
import torch
from .共用 import LAB, ROOT, DATA, OUT, WORK, SEEDS, lookup, txt, sets, js, dump, read
from .联判 import add_derived, combine, evidence
from .择答 import SHORT, BASE
from .候选库 import baseline, bags


def spec(name):
    return dict(底座=name, 门槛=0.35 if name.startswith("三路") else 0.4)


def release():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def dependencies(config):
    """固定依赖方案。每个设置同时用于选文件、跑开发、跑回归和预测一条新问题。"""
    P = set()
    L = set()
    S = set()
    for a in config.values():
        s = a["底座"]
        if s.startswith("直接:"):
            L.add(s.split(":")[1])
        else:
            P.add(s)
        L.update(a.get("意见", {}))
        for name in ["逐项", "分类"]:
            if name in a:
                L.add(a[name])
        if a.get("复查"):
            P.add("A3")
        if a.get("条件"):
            S.add(a.get("副项", "3-清-50"))
    if any(n.endswith("分工") for n in L):
        P.update(("小鹰两标", "合读-清-协同"))
    if any(n.endswith(("选择", "选择示例", "评分", "执行", "拆解")) for n in L):
        P.add("候选组")
    expand = {
        "大均": ["深鹰合", "深千问合"],
        "共识": ["大均", "小鹰两标", "合读-清-协同", "中文-清-全"],
        "通读": ["大均", "合读-清-协同", "中文-清-聚焦"],
        "聚合": ["小鹰两标", "合读-清-协同", "中文-清-聚焦"],
        "联习": ["聚合", "叠0.10", "叠0.25"],
        "组分": ["整合", "择短3", "三路"],
        "整合": ["小鹰两标", "合读-清-协同", "中文-清-全"],
        "语境合": ["上下文", "整合"],
        "新标": ["小鹰再审", "合读-审-协同"],
        "全句": ["上下文", "合读-审-协同", "小鹰再审"],
        "上下文": ["上下文41", "上下文42"],
    }
    for kind in ("鹰", "千问"):
        expand["深" + kind + "合"] = ["深" + kind + t for t in ("0", "2", "02")]
    vec = {}
    raw = set()
    gru = {}
    ch = {}
    if any("邻" in n for n in L):
        raw.update(["小鹰+", "小鹰", "bge"])
    if any(s.startswith("择") for s in P):
        S.add("3-清-50")
    for s in sorted(P):
        if not s.startswith("择"):
            continue
        if "境" in s:
            P.add("上下文")
        if "字" in s:
            P.add("合读-清-协同")
        if "重" in s:
            P.add("合读-审-协同")
    for _ in range(len(expand)):
        for a, b in expand.items():
            if a in P:
                P.update(b)
    for s in S:
        if s.startswith("3-"):
            raw.update(["小鹰+", "小鹰", "bge"])
        else:
            raw.add("小鹰+")
    if "小鹰两标" in P:
        P.update(["小鹰平均", "小鹰旧"])
    single = {
        "小鹰": SHORT[0],
        "小鹰朴素": SHORT[2],
        "小鹰平衡": SHORT[3],
        "小鹰组合": SHORT[1],
        "小鹰旧": BASE[0],
        "小鹰再审": BASE[1],
    }
    for label in sorted(P):
        if label.startswith("深") and label[-1].isdigit():
            kind = "鹰" if label[1] == "鹰" else "千问"
            t = label[len(kind) + 1 :]
            suffix = "joint" if t == "02" else "lse"
            single[label] = f"{kind}-{t}-{suffix}-审"
        if label.startswith("叠"):
            raw.add("小鹰+")
        if label == "候选组":
            vec["小鹰+-0-lse-补"] = (42,)
        if label in single:
            vec[single[label]] = SEEDS
        if label.startswith("合读-"):
            _, v, t = label.split("-")
            gru[label] = [f"{v}_{t}_{i}_小鹰+" for i in SEEDS]
            raw.add("小鹰+")
        if label.startswith("中文-"):
            k = label[3:]
            group = SEEDS if k.startswith("三次") else (42,)
            ch[label] = [f"{k.removeprefix('三次')}-{s}" for s in group]
        if label.startswith("择"):
            S.add("3-清-50")
            raw.update(["小鹰+", "小鹰", "bge"])
            vec.update({k: SEEDS for k in SHORT + BASE})
        if label == "小鹰平均":
            vec.update({k: SEEDS for k in SHORT})
        if label.startswith("上下文") and len(label) > 3:
            vec[f"语境{label[3]}-{label[4]}-lse-审"] = SEEDS
    raw.update(k.split("-")[0] for k in vec if not k.startswith("语境"))
    return P, L, S, vec, raw, gru, ch, single


def weights(config):
    P, L, S, vec, raw, gru, ch, _ = dependencies(config)
    paths = {"稽核训练集.jsonl"}
    for stem, seeds in vec.items():
        paths.update(f"向量/{stem}-{i}.pt" for i in seeds)
    for label, names in gru.items():
        paths.update("合读/" + q + ".pt" for q in names)
    for label, names in ch.items():
        paths.update("中文/" + q + ".pt" for q in names)
    if "三路补" in P:
        paths.update(f"三路/补-R-{s}-{kind}.pt" for s in SEEDS for kind in ("seq", "B", "语义齐", "卷积"))
    for k in P:
        if k.startswith("叠"):
            paths.update(f"迁移/小鹰+_{k}_{i}.pt" for i in SEEDS)
        if k.startswith("择"):
            paths.add("择答/" + k[1:-1] + ".npz")
    for s in S:
        paths.add("搭配/" + s + ".pt")
    if any("邻" in n for n in L):
        paths.add("近邻/语义库.npz")
    return sorted(paths)


def required(config):
    _, L, _, vec, *_ = dependencies(config)
    return sorted({x[0] for x in L} | {x[2] for x in vec if x.startswith("语境")})


@torch.inference_mode()
def simple(texts):
    from .三路 import combine, core
    from GRU.语义 import encode, load_encoder

    x = encode(texts, *load_encoder())[:, 2]
    P = []
    for i in SEEDS:
        z = np.load(ROOT / f"候选/拟合/融合-{i}.npz")
        P.append(combine(*core("补-R", i, texts, x), (z["coef"], z["bias"]))[-1])
    return np.mean(P, 0)


def pool(parts):
    return tuple(np.mean(a, 0) for a in zip(*parts))


def prepare(rows, config, dest):
    from .表征 import textvec
    from .向量学习 import reload
    from .合读 import infer as reader
    from .中文 import infer as chinese
    from .搭配 import infer as pre

    torch.set_num_threads(1)
    assert rows and all(set(r) == {"id", "input"} for r in rows)
    dest.mkdir(parents=True, exist_ok=True)
    titles = txt(rows)
    start = time.monotonic()
    P, L, S, vec, raw, gru, ch, single = dependencies(config)
    V = {}
    C = {}
    side = {}
    heads = {}
    data = {}

    def update(tag):
        print(tag, len(titles), round(time.monotonic() - start, 1), flush=True)

    if P & {"A3", "三路", "关键词", "候选组"}:
        data = baseline(titles)
        for key in P & {"A3", "三路", "关键词"}:
            V[key] = data[key].astype(float)
        update("原版")
        release()
    if "三路补" in P:
        V["三路补"] = simple(titles)
        update("同结构补题")
        release()
    X = {}
    for k in sorted(raw):
        if k in ("鹰", "千问"):
            from .大向量 import encode

            X[k] = encode(k, titles)
        else:
            X[k] = textvec(k, titles)
        update(k)
        release()
    for k, seeds in vec.items():
        if k.startswith("语境"):
            continue
        heads[k] = reload(k, X[k.split("-")[0]], seeds)
    if "候选组" in P:
        opts = bags(data, heads["小鹰+-0-lse-补"][0])
        dump(dest / "候选.json", opts)
    for k, tag in single.items():
        if k in P:
            V[k] = heads[tag][0]
    if "小鹰平均" in P:
        V["小鹰平均"] = pool([heads[k] for k in SHORT])[0]
    if "小鹰两标" in P:
        V["小鹰两标"] = 0.5 * (V["小鹰平均"] + V["小鹰旧"])
    for name in P:
        if name.startswith("叠"):
            from .迁移 import infer as transfers

            V[name] = transfers(X["小鹰+"], name)
    for name, keys in gru.items():
        _, C[name], V[name] = pool([reader(k, titles, X["小鹰+"][:, 0]) for k in keys])
        update(name)
    for name, keys in ch.items():
        V[name], C[name] = pool([chinese(k, titles) for k in keys])
        update(name)
        release()
    for key in S:
        side[key] = pre(key, {k: v[:, 0] for k, v in X.items()})
        np.savez(dest / (key + ".npz"), **side[key])
    if any("邻" in s for s in L):
        from .近邻 import query, refer

        records, k = query(titles, emb={k: v[:, 0] for k, v in X.items()})
        dump(dest / "相邻.json", refer(records, k["合用"]))
    if any(s.startswith("择") for s in P):
        for name, heads_ in [("组零", SHORT), ("组一", BASE)]:
            V[name], C[name] = pool([heads[k] for k in heads_])
    # 小表存放逐题分数、意图组合等中间结果，语言模型独立启动。没有参考答案。
    np.savez(dest / "分类分.npz", **V)
    np.savez(dest / "计数分.npz", **C)
    dump(dest / "输入.json", dict(题面=rows, 设置=config))
    update("已完成分类")
    release()


def stage(model, size, dest, batch=3):
    """运行锁定方案需要的语言模型部分。每个模型在同一批题上只取一次结果。"""
    from .问法 import answer
    from .判读 import llmrun

    info = js(dest / "输入.json")
    rows = info["题面"]
    P, L, S, vec, *_ = dependencies(info["设置"])
    tag = str(size)
    opts = js(dest / "候选.json") if "候选组" in P else None
    for name in sorted(L):
        if not name.startswith(tag):
            continue
        path = dest / (name + ".json")
        if path.exists():
            assert [r["id"] for r in js(path)["记录"]] == [r["id"] for r in rows]
            continue
        flag = name[1:]
        if flag in ("直出", "选择", "直出示例", "选择示例"):
            llmrun(
                model, rows, "选择" if "选择" in flag else "直出", "示例" in flag, path, False, opts, 2
            )
        elif flag in ("仅目录", "目录码", "示例码", "目录词"):
            from .目录选择 import generate

            generate(model, rows, flag, path)
        elif flag in ("执行", "拆解"):
            from .拆问 import ask

            ask(model, rows, opts, path, flag, batch=batch)
        elif flag == "分工":
            from .分工 import ask

            v = np.load(dest / "分类分.npz")
            ask(model, rows, 0.5 * (v["小鹰两标"] + v["合读-清-协同"]), path, batch)
        else:
            ref = None
            if "邻" in flag:
                train = read(DATA / "复核训练集.jsonl")
                ref = [[train[i] for i in ix] for ix in js(dest / "相邻.json")]
            mode = "评分" if flag.endswith("评分") else "生成"
            assert mode == "评分" or flag.endswith("生成")
            answer(
                model,
                rows,
                path,
                mode,
                "短" not in flag,
                opts if mode == "评分" else None,
                ref,
                batch=batch,
            )
        print("本地模型输出完成", name, flush=True)
    keys = [k for k in vec if k.startswith("语境" + tag)]
    if keys:
        from .语境 import vector
        from .向量学习 import reload

        x = torch.from_numpy(vector(model, txt(rows))).float()
        data = {}
        for k in keys:
            p, c = reload(k, x)
            data[k] = p
            data[k + "数"] = c
        np.savez(dest / f"读句{size}.npz", **data)


def saved(dest):
    info = js(dest / "输入.json")
    qs = info["题面"]
    config = info["设置"]
    P, L, S, vec, *_ = dependencies(config)
    V = dict(np.load(dest / "分类分.npz"))
    C = dict(np.load(dest / "计数分.npz"))
    side = {k: dict(np.load(dest / (k + ".npz"))) for k in S}
    W = {k: js(dest / (k + ".json"))["记录"] for k in sorted(L)}
    for key, a in W.items():
        assert [r["id"] for r in a] == [r["id"] for r in qs]
    for k in vec:
        if not k.startswith("语境"):
            continue
        f = np.load(dest / f"读句{k[2]}.npz")
        name = "上下文" + k[2] + k[4]
        V[name] = f[k]
        C[name] = f[k + "数"]
    if "上下文" in P:
        names = ["上下文41", "上下文42"]
        V["上下文"], C["上下文"] = pool([(V[k], C[k]) for k in names])
    for name in P:
        if name.startswith("择"):
            from .择答 import apply

            names = ["组零", "组一"]
            if "字" in name:
                names.append("合读-清-协同")
            if "重" in name:
                names.append("合读-审-协同")
            if "境" in name:
                names.append("上下文")
            V[name] = apply(
                name[1:-1], int(name[-1]), [V[k] for k in names], [C[k] for k in names], side["3-清-50"]
            )[1]
    return add_derived(V), W, evidence(W), side, txt(qs)


def finish(dest):
    info = js(dest / "输入.json")
    cfg = info["设置"]
    args = saved(dest)
    pred = {}
    scores = {}
    for key, s in cfg.items():
        a, p = combine(*args, s)
        assert a.any(1).all() and p.shape == (len(info["题面"]), len(LAB)) and np.isfinite(p).all()
        pred[key] = [[LAB[i] for i in z] for z in sets(a)]
        scores[key] = p
    return pred, scores
