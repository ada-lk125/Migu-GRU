# Migu-GRU · 中文体育问题要查哪些资料？

用户问“布里兰最近战绩比分”，得先查赛程，找出最近踢了哪几场，再查每场的比分。换成“开拓者和勇士今天比分”，双方和日期都有了，直接查比分就够了。

Migu-GRU 负责判断这一步该查什么。输入一句中文体育问题，模型从 [80 条知识路径](共享数据/维度目录.json)中选出一条或多条，交给下游查询。它本身不查实时比分，也不生成比赛解说。

**建议先跑 A3 补选 GRU。** 仓库已包含权重，CPU 就能运行。想先看实验，可以下载[逐题结果 Excel](测试结果.xlsx)，或把[研究演示](研究成果.html)下载到本地，用浏览器打开。

## 跑第一道题

以下命令适用于 macOS 和 Linux 的 Bash 或 Zsh，项目实测使用 Python 3.10.19。只跑 GRU 时，可以跳过三个大模型的权重下载。

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ada-lk125/Migu-GRU.git
cd Migu-GRU
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m GRU.推理 --问题 '布里兰最近战绩比分'
```

A3 的实际输出为

```json
["赛事数据知识—赛程", "赛事数据知识—比赛—比分"]
```

在 Python 里处理多道题时，模型只需加载一次。

```python
from GRU.推理 import GRUPredictor

model = GRUPredictor()
print(model.predict(["世界杯赛程", "法国vs西班牙进球集锦"]))
```

也可以用 JSONL 批量输入。每行必须有 `input`，可选的 `id` 会随 `paths` 一起返回。

```sh
printf '%s\n' '{"id":1,"input":"世界杯赛程"}' '{"id":2,"input":"法国vs西班牙进球集锦"}' | python -m GRU.推理 --jsonl
```

## 为什么保留 A3

[关键词 A0](关键词/推理.py)按命中的短语给路径打分。[A3](GRU/推理.py)让两套 GRU 分别读题，一套逐项选路径，另一套同时给所有路径打分，再按[补选规则](GRU/补选.py)合并判断。[实验版 F5](研究/排序.py)在两套 GRU 意见不同时，给几套完整答案重新打分。

开头那两道题正好说明了重排的得失。表里把完整路径简写成了“赛程”和“比分”。

| 用户原话 | 应该查 | A3 | F5 |
| --- | --- | --- | --- |
| 开拓者和勇士今天比分 | 比分 | 赛程＋比分 | 比分 |
| 布里兰最近战绩比分 | 赛程＋比分 | 赛程＋比分 | 比分 |

F5 两次都删掉了赛程。第一题删对了，第二题却丢了找场次的线索。可以在[逐题记录](共享数据/验证.jsonl)里搜索 `FL-D-010` 和 `VR-T-010` 核对。

## 实测结果

运行 `python 测试.py`，脚本会重新预测，并逐题检查输出与保存的记录是否一致。下表统计整题答对数。路径顺序不影响得分，漏选或多选一项都算错。

| 题组 | 题数 | A0 关键词 | A3 补选 GRU | F5 重排 |
| --- | ---: | ---: | ---: | ---: |
| 开发 | 101 | 61 | 69 | 72 |
| 11 月 26 日最终 200 | 200 | 128 | 139 | 140 |
| 视频与回合 | 200 | 117 | 130 | 129 |
| 留用历史 | 200 | 175 | 162 | 162 |
| 历史专项 | 64 | 31 | 40 | 41 |
| 比分 | 20 | 11 | 14 | 14 |
| 全链路 | 13 | 5 | 6 | 7 |

F5 在开发题上多答对 3 道，提升都来自单项题。26 道双项题中，A3 和 F5 都有 12 道漏选。再看视频与回合，F5 改对 1 道，又改错 2 道。重排暂时没解决漏选问题，所以保留 A3。关键词在留用历史题上答对 175 道，也值得保留作对照。

这些题用于开发和历史复测。现有日志无法充分确认新题与训练数据在会话和比赛上互相独立，[正式独立验收](共享数据/资格.json)合格题数为 0。表中成绩不能当作线上准确率。

## 复现实验

A3 的权重对应 [10,123 条训练样本](最终训练集.jsonl)。为比较训练方法，项目另取了 9,903 条[同题对照样本](研究/同题.jsonl)。下面的命令默认用后者修订后的标签，从头训练并行 GRU，加上排序损失，再跑开发题。

```sh
python -m GRU.训练 --kind par --rank --seed 42 --out 对照.pt
python 测试.py --weights 对照.pt
```

输出文件名必须未被占用。这个实验训练的是 B2 对照组。A3 经历过续训，从头训练不会得到相同的权重。

<details>
<summary>切换训练数据、GRU 结构和其他模型</summary>

- `--data revised` 使用修订标签，`old` 使用修订前的标签，`10123` 使用定版训练集。研究集可用 `--fold 0`、`1` 或 `2` 留一折评测。
- `--kind par` 为并行模型，`bi` 为双向模型，`seq` 为顺序模型。省略 `--rank` 可关闭排序损失。

关键词只需基础依赖。以下命令先测现有规则，再重新统计短语并复测。

```sh
python 测试.py --method keyword
python -m 研究.对照训练 keyword --out 新规则
python 测试.py --method keyword --extra 新规则
```

中文 BERT、中文 T5 和 Qwen 的大权重由 Git LFS 管理。先安装 Git LFS，建议另建 Python 3.10 环境。Qwen 需要 Apple Silicon 和 MLX。

```sh
git lfs install --local
git lfs pull
python -m pip install -r 可选依赖.txt
python 对照.py bert '世界杯赛程'
```

模型名可换为 `bert`、`t5` 或 `qwen`。[对照训练脚本](研究/对照训练.py)冻结这三种模型的主干，分别训练分类头、数量头或并行路径头。默认训练一轮，可用 `--steps 1` 试跑。

</details>

## 实验记录与交付

- [实验说明](实验说明.md)记录样本来源和评分口径。[模型优化及优缺点](模型优化及优缺点.md)解释模型结构与训练目标，[优化记录](优化.md)说明哪些改动保留了下来。
- [验收记录](验收.md)列出文件和检查结果。[环境备份与封存记录](GitHub.md)说明如何恢复原机环境，以及哪些题不能再用于盲测。
- 训练原话和逐题结果仅限授权范围。按[交付清单](SHA256.json)复制文件，排除虚拟环境、私人附件和封存目录。

<details>
<summary>校验并复制交付文件</summary>

先执行 `git lfs pull` 下载完整权重。在仓库根目录运行下面的命令，校验失败或目标目录已存在时会停止。

```sh
python - <<'PY'
from pathlib import Path
import hashlib, json, shutil
out = Path('../数据训练交付')
manifest = Path('SHA256.json')
items = json.loads(manifest.read_text())
for name, digest in items.items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)
out.mkdir()
for name in [*items, manifest.name]:
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(name, out / name)
PY
```

</details>
