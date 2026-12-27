"""A3 的可选推理入口。保留原版的权重、补选口径、预测接口。"""

import argparse
import json

import torch

from .推理 import GRUPredictor
from .模型 import decode
from .补选 import combinations, gru_clear, narrow
from .预处理 import clean, encode


def needs_parallel(raw, clear, pairs):
    # 明确线索须与并行答案核对。其余情况参见 narrow 的 trust_parallel 分支。
    # 只有顺序单选落在唯一组合之外时，并行答案才能改变 narrow 的返回值。
    return bool(clear) or (
        len(pairs) == 1 and len(raw) == 1 and raw[0] not in pairs[0]
    )


class LazyGRUPredictor(GRUPredictor):
    @torch.inference_mode()
    def one(self, text, parts=False):
        if parts or not isinstance(text, str):
            # F5、诊断及输入异常继续使用原路径，不伪造并行分支的结果。
            return super().one(text, parts)
        q = encode(text, self.v)
        raw = self.seq.predict(q)
        clear = gru_clear(clean(text))
        pairs = combinations(text)
        if needs_parallel(raw, clear, pairs):
            alt = decode(self.par([q]), self.t)[0]
            if clear and set(alt) == clear:
                return [self.paths[i] for i in alt]
            selected = narrow(raw, alt, pairs, trust_parallel=True)
        else:
            selected = narrow(raw, (), pairs, trust_parallel=False)
        return [self.paths[i] for i in selected]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--问题", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        print(json.dumps(LazyGRUPredictor().one(args.问题), ensure_ascii=False))
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
