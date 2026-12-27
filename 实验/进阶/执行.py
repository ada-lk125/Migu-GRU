"""定版与评测。正式运行只取题面，所有分支都写完预测以后，另起进程用核分.py 读取答案。"""

from pathlib import Path
import argparse, sys, os, shutil, json, time, hashlib, tempfile, platform, contextlib
import numpy as np
from .共用 import WORK, OUT, DATA, DEP, ROOT, LAB, txt, sets, js, dump, read, sha, dev, y
from .核分 import OLD, results, load_plan, check_inputs, document, verify, once, lines
from .推理 import prepare, stage, finish, required, dependencies, weights
from .本地问答 import FIX
from .公开权重 import M

BASE_DIR = OUT / "推理记录"


def model(tag):
    if tag == "G":
        from .另一架构 import GemJudge

        return GemJudge()
    from .判读 import Judge

    return Judge(int(tag))


def install(cfg, download=False):
    from .公开权重 import get
    from .本地问答 import Repository

    _, _, _, _, keys, *_ = dependencies(cfg)
    for key in sorted({w.rstrip("+") for w in keys}):
        if key in M:
            get(key, download)
    for tag in required(cfg):
        if tag == "G":
            from 实验.答案判别 import checkweights

            checkweights(download)
        else:
            r = Repository(int(tag))
            r.meta()
            if download:
                r.download()


def external(cfg):
    from .公开权重 import get
    from .本地问答 import Repository

    meta = {}
    for k in sorted({w.rstrip("+") for w in dependencies(cfg)[4]}):
        if k not in M:
            continue
        folder = get(k, False)
        rec = js(Path(str(folder) + ".index"))
        meta[k] = dict(
            版本=M[k],
            权重=[r["lfs"]["sha256"] for r in rec["siblings"] if r["rfilename"] == "model.safetensors"],
            元数据={f.name: sha(f) for f in sorted(folder.iterdir()) if f.suffix in (".json", ".txt")},
        )
    for tag in required(cfg):
        if tag == "G":
            from 实验.答案判别 import checkweights

            meta["G"] = checkweights()
        else:
            r = Repository(int(tag))
            r.meta()
            meta[tag] = dict(
                版本=FIX[int(tag)],
                元数据={
                    f.name: sha(f) for f in sorted(r.folder.iterdir()) if f.suffix in (".json", ".jinja")
                },
            )
    return meta


def confirm(cfg):
    saved = js(OUT / "依赖版本.json")
    current = json.loads(json.dumps(external(cfg), ensure_ascii=False))
    for name in current:
        assert current[name] == saved[name], name


def deploy(cfg):
    assert not (OUT / "版本锁.json").exists()
    files = []
    for name in weights(cfg):
        if name == "稽核训练集.jsonl":
            continue
        src = WORK / name
        dst = DEP / name
        assert src.is_file(), src
        dst.parent.mkdir(exist_ok=True, parents=True)
        if name.startswith("择答/"):
            # 发布时只留学到的参数。训练时生成的开发分数不属于模型的一部分。
            z = np.load(src)
            np.savez(dst, **{k: z[k] for k in z.files if k.startswith("w")})
        elif dst.exists():
            assert sha(dst) == sha(src)
        else:
            shutil.copy2(src, dst)
        files.append(dst)
    return files


def lock(plan):
    from .联判 import inspectdev, combine
    from .共用 import metrics

    cfg = plan["设置"]
    assert plan["展示"] == list(cfg)
    assert set(plan["方法"]) | {plan["次对照"]} == set(cfg)
    assert len(cfg) == len(plan["展示"]) and {"A3", "上轮三路", "关键词"} <= set(cfg)
    assert plan["开发首选"] in cfg
    assert not (OUT / "版本锁.json").exists()
    # 先按开发数据核验选择，不打开回归答案。
    verify(OLD / "版本锁.json")
    assert len(dev()) == 101 and len(LAB) == 80 and len(read(DATA / "稽核训练集.jsonl")) == 9906
    assert sha(DATA / "稽核训练集.jsonl") == js(OUT / "二次复核.json")["sha256"]
    frozen = deploy(cfg)
    args = inspectdev()
    pred = {name: combine(*args, s)[0] for name, s in cfg.items()}
    plan["开发"] = {name: metrics(y(dev()), z) for name, z in pred.items()}
    assert plan["开发"][plan["开发首选"]]["ok"] == max(a["ok"] for a in plan["开发"].values())
    once(OUT / "选择.json", plan)
    once(OUT / "依赖版本.json", external(cfg))
    lines(
        OUT / "开发定版.jsonl",
        [
            dict(
                id=q["id"],
                input=q["input"],
                target=q["target"],
                预测={name: sets(x[i : i + 1])[0] for name, x in pred.items()},
            )
            for i, q in enumerate(dev())
        ],
    )
    paths = [
        OUT / s
        for s in (
            "事前约定.md",
            "筛选方法.md",
            "选择.json",
            "开发定版.jsonl",
            "依赖版本.json",
            "二次复核.json",
            "标注口径.json",
            "补样.json",
            "开发筛选.json",
        )
    ]
    paths.extend(
        [
            OLD / "版本锁.json",
            OLD / "数据锁.json",
            OLD / "预测锁.json",
            ROOT / "预测.py",
            ROOT / "数据封存.py",
        ]
    )
    paths.extend(
        [p for p in DATA.iterdir() if p.suffix in (".jsonl", ".json") and p.name != "回归200答案.jsonl"]
    )
    paths.extend([p for p in (ROOT / "实验/进阶").glob("*.py") if p.is_file()])
    paths.extend(frozen)
    once(OUT / "版本锁.json", document(paths))
    print("已锁定", len(paths), "项", sha(OUT / "版本锁.json"), list(cfg))


def formal(part):
    plan = load_plan()
    verify(OLD / "版本锁.json")
    rows = check_inputs()
    cfg = plan["设置"]
    state = BASE_DIR / "标识.json"
    if part == "分类":
        assert not (BASE_DIR / "输入.json").exists()
        confirm(cfg)
        BASE_DIR.mkdir(exist_ok=True, parents=True)
        once(state, dict(版本=sha(OUT / "版本锁.json"), 题面=sha(DATA / "回归200题目.jsonl")))
        prepare(rows, cfg, BASE_DIR)
        return
    assert js(state) == dict(版本=sha(OUT / "版本锁.json"), 题面=sha(DATA / "回归200题目.jsonl"))
    assert js(BASE_DIR / "输入.json") == dict(题面=rows, 设置=cfg)
    if part in required(cfg):
        confirm(cfg)
        m = model(part)
        stage(m, part, BASE_DIR)
    elif part == "写出":
        pred, scores = finish(BASE_DIR)
        scorefile = BASE_DIR / "各路得分.npz"
        if not scorefile.exists():
            np.savez_compressed(scorefile, **scores)
        results(rows, pred, [p for p in BASE_DIR.iterdir() if p.suffix in (".json", ".npz")], OUT)
        print("已封存", len(rows), "行", len(pred), "种，未读取答案", sha(OUT / "预测锁.json"))
    else:
        raise ValueError(part)


def predict(q, nm=None, download=False):
    plan = load_plan()
    name = nm or plan["开发首选"]
    cfg = {name: plan["设置"][name]}
    if download:
        install(cfg, True)
    confirm(cfg)
    with tempfile.TemporaryDirectory(prefix="local-paths-") as d:
        dest = Path(d)
        prepare([{"id": "query", "input": q}], cfg, dest)
        for tag in required(cfg):
            stage(model(tag), tag, dest)
        pred, _ = finish(dest)
        return pred[name][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    arg = ap.add_mutually_exclusive_group(required=True)
    arg.add_argument("--问题")
    arg.add_argument("--步骤", choices=["分类", "4", "9", "G", "写出"])
    arg.add_argument("--准备模型", action="store_true")
    ap.add_argument("--模型", help="取选择.json的展示名。省略时为开发首选。")
    opt = ap.parse_args()
    if opt.步骤:
        formal(opt.步骤)
    elif opt.准备模型:
        plan = load_plan()
        cfg = plan["设置"]
        if opt.模型:
            cfg = {opt.模型: cfg[opt.模型]}
        install(cfg, True)
        confirm(cfg)
        print("模型已核对")
    else:
        if not opt.问题.strip():
            ap.error("请输入原话")
        with contextlib.redirect_stdout(sys.stderr):
            p = predict(opt.问题, opt.模型)
        print(json.dumps(p, ensure_ascii=False))


if __name__ == "__main__":
    main()
