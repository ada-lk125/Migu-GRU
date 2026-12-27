"""离线比较 GLiClass 的中文路径短名与短名加说明。运行 python -m 实验.标签描述。
附加 --只复算 可从已保存的两份分数重新选择门槛并复核统计，不加载模型。

独立安装推理依赖，沿用项目中的 torch 和 transformers：
python -m pip install --target ~/Library/Caches/migu-gli/lib --no-deps gliclass==0.1.22
仅在缺少公开权重时，通过项目环境的 hf 工具下载固定版本到独立目录。
hf download knowledgator/gliclass-multilang-mini --revision 0bd888b6c3ef9fca5f0a9d407bddfbbc7623486b model.safetensors tokenizer.json spm.model added_tokens.json config.json special_tokens_map.json tokenizer_config.json --local-dir ~/Library/Caches/migu-gli/model
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "结果/标签描述"
CACHE = Path.home() / "Library/Caches/migu-gli"
MODEL_ID = "knowledgator/gliclass-multilang-mini"
REVISION = "0bd888b6c3ef9fca5f0a9d407bddfbbc7623486b"
FILES = {
    "model.safetensors": "440d8f17603d3e6f7d13a4fe7ffa7e9ef2c5a2581cceccb2f643334b92c8aea8",
    "tokenizer.json": "77e1661635eafe733781f83318eececcdf1190bc4c3199b32e5abb9def39daf4",
    "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
    "added_tokens.json": "b867d6af444d3de86cc1db4b6cc8dfe02aa5cff45c51282604a4680972f76d40",
    "config.json": "3277f133289a26eb34f75f3b99c5739321827b6361c83974d2e4eca13b988aae",
    "special_tokens_map.json": "b2f1b2f15f29a6b6d9d6ea4eca1675d2c231a71477f151d48f79cc83a625ba21",
    "tokenizer_config.json": "9e1c2981880005bda229880ee44131d94d50e3dc620347ac3896a87fdaef2698",
}
CATALOG = (ROOT / "GRU/目录.json").read_bytes()
if hashlib.sha256(CATALOG).hexdigest() != "03325d870c722c30dfad4257105c8fcad6937122b0ee36e2032e1762df734784":
    raise ValueError("请按新目录核对短名与说明的顺序")
PATHS = json.loads(CATALOG)
# 依目录顺序给同名叶子消歧。说明由目录及训练集中的问法归纳。
LABELS = """赛事：有哪些体育赛事
赛季：赛季起止和届次
赛程：什么时候比赛、对阵安排和签表
比分：几比几、胜负结果和谁赢了
比赛阵容：首发或替补名单
比赛事件：进球、犯规、关键回合和逆转过程
比赛技术统计：整场比赛的数据
主客场：谁是主队或客队
比赛场地：在哪里打、场馆名称和地址
场馆容量：可容纳多少观众
排名：第几名和排行榜
积分：积分榜或当前积了多少分
球员统计：个人进球数、得分等数据
球队统计：全队总得分或近期战绩
比赛状态：正在打吗、开始或结束了吗
赛事组织关系：分组、阶段和轮次
球队参赛事：哪些队参加该赛事
球队参赛季：哪些队升降级
球队参比赛：本场对阵双方
运动员参赛事：选手参赛名单和资格
运动员参比赛：选手参与哪一场
运动员所属球队：效力哪支队、有哪些队员
教练所属球队：谁是主教练
人物伤病记录：过去何时受伤、伤病史
人物转会记录：签约和交易经历
个人荣誉：谁获奖、个人冠军头衔
球队荣誉：历届冠军队和夺冠次数
赛事历史纪录：历史上有哪些纪录
赛事商业规则：奖金分配及赞助商
运动员图片视频：个人精彩集锦和照片
赛事图片视频：比赛直播、回放、录像和集锦
球员相关内容：球星纪录片
球队相关内容：球队宣传片或纪录片
单场相关内容：关于某场比赛的报道
赛事相关内容：整个赛事的专题
赛事基础资料：赛事介绍和举办地
比赛规则：几局几胜、时长或判罚
排名规则：同分如何排序
晋级规则：出线条件和席位
积分规则：赢一场能得几分
球员知识：个人资料、身高、年龄和经历
球员技术特色：个人打法特点
人物故事：绰号来历和轶事
队徽：球队标志
球队大图：高清球队图片
全队合影：集体照
主客场球衣：队服样式和颜色
球队成立时间：俱乐部哪年建队
团队技术特色：整体打法和风格
球队故事：建队历程和典故
球队成员位置：队员名单和场上位置
球衣号码：穿几号、几号是谁
新闻：最新消息或动态
采访：赛后发言、本人回应
伤病动态：最近伤情和复出消息
转会动态：交易传闻和引援进展
官方公告：正式通知或处罚
赛前前瞻：赛前预测和分析
赛后总结报道：回顾比赛和赛后复盘
赛前看点：本场有哪些亮点值得关注
AI赛后总结：生成赛事总结
赛事日报：今日赛事综述
球员表现分析：分析个人发挥和胜负原因
球队表现分析：球队为什么赢或输
战术分析：攻防策略和战术安排
赛中形势分析：当前局势和比赛走势
球员坐标：运动员实时位置
球坐标：球的实时位置
器材坐标：器材实时位置
运动轨迹：移动路径
落点：球落在哪里
击球点：击球位置
触球点：接触球的位置
速度：移动有多快
加速度：速度的变化率
跑动距离：跑了多少公里
热区：活动密集区域
空间位置：场上相对位置
阵型变化：队形如何调整
数据知识沉淀治理：联网搜集整理数据""".splitlines()
MODES = ("短名", "短名加说明")
GROUP_SIZE = 20
BATCH = 4


def verify_model():
    for filename, expected in FILES.items():
        digest = hashlib.sha256()
        with (CACHE / "model" / filename).open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{filename} 校验失败")


def scorer():
    verify_model()
    import torch
    from transformers import AutoTokenizer

    sys.path.insert(0, str(CACHE / "lib"))
    try:
        import gliclass
    finally:
        sys.path.pop(0)
    if gliclass.__version__ != "0.1.22":
        raise ValueError("请安装 gliclass==0.1.22")
    torch.set_num_threads(1)
    directory = CACHE / "model"
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = gliclass.GLiClassModel.from_pretrained(
        directory, local_files_only=True, dtype=torch.float32
    ).eval()

    @torch.inference_mode()
    def score(texts, mode):
        if mode not in MODES:
            raise ValueError(mode)
        labels = [x.partition("：")[0] if mode == MODES[0] else x for x in LABELS]
        if len(set(labels)) != len(labels) or len(labels) != len(PATHS):
            raise ValueError("标签与目录未一一对应")
        out = np.empty((len(texts), len(labels)), dtype=np.float32)
        # 避免用户原文中的特殊串被分词器识别为标签分界符。
        clean = [s.replace("<<", "＜＜") for s in texts]
        for j in range(0, len(labels), GROUP_SIZE):
            group = labels[j:j + GROUP_SIZE]
            # 与 GLiClass uni-encoder 一致，每组额外给一个拒选项，不纳入输出。
            prefix = "".join("<<LABEL>>" + x for x in [*group, "以上都不符合"]) + "<<SEP>>"
            for i in range(0, len(clean), BATCH):
                queries = [prefix + s for s in clean[i:i + BATCH]]
                tokens = tokenizer(queries, padding=True, truncation=True, max_length=512, return_tensors="pt")
                if not (tokens.input_ids == model.config.text_token_index).sum(1).eq(1).all():
                    raise ValueError("标签过长或分词器异常")
                logits = model(**tokens, max_num_classes=len(group) + 1).logits
                out[i:i + BATCH, j:j + len(group)] = logits[:, :len(group)].sigmoid().numpy()
        if not np.isfinite(out).all():
            raise ValueError("分数中存在非有限值")
        return out
    return score


def select(scores, threshold):
    chosen = scores >= threshold
    chosen[np.arange(len(scores)), scores.argmax(axis=1)] = True
    return [[PATHS[k] for k in np.flatnonzero(row)] for row in chosen]


def make():
    """从固定开发结果读取写法和门槛。推理无需访问开发题、训练题或网络。"""
    choice = json.loads((OUT / "开发汇总.json").read_text(encoding="utf-8"))["选定"]
    score = scorer()

    def predict(texts: list[str]) -> list[list[str]]:
        return select(score(texts, choice["写法"]), choice["门槛"])
    return predict


def metrics(rows, predictions):
    gold = [set(row["target"].splitlines()) for row in rows]
    y = np.array([[p in line for p in PATHS] for line in gold])
    pred = np.array([[p in line for p in PATHS] for line in predictions])
    hit = (y == pred).all(1)
    multi = y.sum(1) > 1
    tp = (pred & y).sum(0)
    n = pred.sum(0) + y.sum(0)
    return {
        "题数": len(rows), "全对": int(hit.sum()), "整题准确率": float(hit.mean()),
        "Micro-F1": float(2 * tp.sum() / n.sum()),
        "Macro-F1": float((2 * tp[n > 0] / n[n > 0]).mean()),
        "多项数": int(multi.sum()), "多项全对": int((multi & hit).sum()),
        "多项漏选": int((multi & (y & ~pred).any(1)).sum()),
        "单项多选": int((~multi & (pred.sum(1) > 1)).sum()),
    }


def fingerprints():
    files = [ROOT / "数据/开发集.jsonl", *(OUT / (mode + ".npy") for mode in MODES)]
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def summarize(rows, seconds):
    def rank(item):
        return item["全对"], -item["多项漏选"], -item["单项多选"], item["Micro-F1"]

    predictions = [dict(id=row["id"]) for row in rows]
    comparison, sweep = [], []
    for mode in MODES:
        scores = np.load(OUT / (mode + ".npy"), allow_pickle=False)
        if scores.shape != (len(rows), len(PATHS)) or not np.isfinite(scores).all():
            raise ValueError("开发分数格式异常")
        for threshold in [i / 100 for i in range(50, 100, 5)] + [0.98, 0.99, 1.0]:
            pred = select(scores, threshold)
            sweep.append({"写法": mode, "门槛": threshold, **metrics(rows, pred)})
        best = max((item for item in sweep if item["写法"] == mode), key=rank)
        comparison.append(best)
        for item, labels in zip(predictions, select(scores, best["门槛"])):
            item[mode] = labels
    (OUT / "开发预测.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in predictions), encoding="utf-8"
    )
    summary = {
        "模型": MODEL_ID, "版本": REVISION, "gliclass": "0.1.22",
        "方法": "不微调。短名按目录消歧，说明参考目录与训练问法撰写。按目录顺序每20项加一个拒选项，拼接四组sigmoid分数，选过门槛的路径并保留最高分路径。",
        "开发口径": "同一开发集选择写法和门槛并计分。先比全对，再比多项漏选少、单项多选少、Micro-F1高。分数矩阵行按开发集，列按GRU目录。",
        "CPU单线程批大小": BATCH, "推理秒数": seconds,
        "SHA256": fingerprints(),
        "选定": max(comparison, key=rank), "对照": comparison, "全部门槛": sweep,
    }
    (OUT / "开发汇总.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


def dev(recount=False):
    rows = [json.loads(x) for x in (ROOT / "数据/开发集.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != 101 or any(not r["target"] or not set(r["target"].splitlines()) <= set(PATHS) for r in rows):
        raise ValueError("请核对开发集")
    if recount:
        previous = json.loads((OUT / "开发汇总.json").read_text(encoding="utf-8"))
        if previous["SHA256"] != fingerprints():
            raise ValueError("开发集或分数文件已改变，请重新推理")
        return summarize(rows, previous["推理秒数"])
    score = scorer()
    OUT.mkdir(parents=True, exist_ok=True)
    seconds = {}
    for mode in MODES:
        start = time.perf_counter()
        matrix = score([row["input"] for row in rows], mode)
        seconds[mode] = time.perf_counter() - start
        np.save(OUT / (mode + ".npy"), matrix)
        print(f"{mode}推理完成，耗时 {seconds[mode]:.1f} 秒", flush=True)
    summarize(rows, seconds)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="比较 GLiClass 在 101 道开发题上的两种中文标签写法")
    parser.add_argument("--只复算", action="store_true", help="从本地分数复核开发结果")
    dev(parser.parse_args().只复算)
