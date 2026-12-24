# 中文体育问题要查哪些资料

输入一句问题，返回回答它必须查询的知识路径。推荐使用 **A3 补选 GRU**。权重对应 10,123 条训练数据，输出范围为 80 条路径。优先看[研究演示](研究成果.html)和[结果表](测试结果.xlsx)。开发集用于选方案，严格独立验收尚无合格题。

## 运行 A3

在项目根目录运行。实测 Python 3.10.19，已有环境可直接用 `source .venv-gru5/bin/activate`。新机器可用下列命令建环境，模型权重随项目提供。

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m GRU.推理 --问题 '开拓者和勇士今天比分'
printf '%s\n' '{"id":1,"input":"世界杯赛程"}' '{"id":2,"input":"战术犯规怎么判罚？"}' | python -m GRU.推理 --jsonl
python 测试.py
```

上面的单题是开发集 FL-D-010。A3 会多报赛程，这是保留的真实误例。批量可将 JSONL 文件重定向到标准输入。常驻使用 `python -m GRU.推理 --jsonl`，进程收到一行就返回一行，输入结束时退出。程序调用可复用 `from GRU.推理 import GRUPredictor` 创建的实例，调用 `predict(问题列表)`。仅推理只需 GRU 目录与基础依赖。

## 复现实验

```sh
python -m GRU.训练 --kind par --rank --seed 42 --out 对照.pt
python 测试.py --weights 对照.pt
```

从头训练并行排序对照 B2，输出必须是新文件。省略 --rank 为普通训练，--kind bi 为双向，--kind seq 为顺序。--data 可选 revised（默认）、old 或 10123。研究集可用 --fold 0、1、2 留一折评测。重训结果不覆盖定版。旧权重经历了续训，不能用从头训练重建相同参数。

## 其他方法

关键词使用基础依赖。中文 BERT、中文 T5 和 Qwen 建议在单独的 Python 3.10 环境安装可选依赖。Qwen 使用 Apple Silicon 与 MLX，基础权重、适配器和输出头均在本地。运行时无需联网。

```sh
python -m pip install -r 可选依赖.txt
python 对照.py bert '世界杯赛程'
python 测试.py --method keyword
python -m 研究.对照训练 keyword --out 新规则
python 测试.py --method keyword --extra 新规则
```

方法名可换为 keyword、bert、t5、qwen。关键词重新统计全量短语，其他三种只更新分类头、数量头或并行路径头，冻结主干。默认一轮，可用 --steps 1 试跑。额外参数只供研究，不能据此重建历史预训练过程。

## 文件入口

- [最终训练集](最终训练集.jsonl)与[维度定义](共享数据/维度目录.json)供核对。共享数据保存开发、回归和资格记录，研究目录保存 F5 与同题对照。
- [优化取舍](优化.md) · [实验口径](实验说明.md) · [模型原理](模型优化及优缺点.md) · [验收记录](验收.md)
- 对外请按[交付清单](SHA256.json)选取文件。排除虚拟环境、私人附件和封存目录。训练原话及逐题结果仅限授权范围。

### 只复制交付内容

如需准备授权范围内的本地交付副本，可在根目录执行以下命令。它只复制清单内的文件和清单自身，校验失败或目标目录已存在时停止。工作目录和安全备份都包含不可直接外发的材料。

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
