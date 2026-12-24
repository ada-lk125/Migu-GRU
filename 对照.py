"""三个深度学习对照和关键词基线共用的批量预测接口。"""

import argparse
import importlib
import json
from pathlib import Path

METHODS = {"keyword": "关键词", "bert": "中文BERT", "t5": "中文T5", "qwen": "Qwen"}


def predictor(method, extra=None):
    paths = json.loads((Path(__file__).parent / "GRU/目录.json").read_text())
    run = importlib.import_module(METHODS[method] + ".推理").predictor(extra)

    def predict(texts):
        return [[paths[i] for i in ids] for ids in run(texts)]

    return predict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=METHODS)
    p.add_argument("texts", nargs="+")
    a = p.parse_args()
    print(json.dumps(predictor(a.method)(a.texts), ensure_ascii=False))
