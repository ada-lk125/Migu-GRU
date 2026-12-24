import argparse
import hashlib
import json
import sys
from pathlib import Path

from .模型 import PathGRU, SetGRU, decode, torch
from .补选 import combinations, gru_clear, narrow
from .预处理 import clean, encode

HOME = Path(__file__).resolve().parent


class GRUPredictor:
    def __init__(self):
        cfg = json.loads((HOME / "配置.json").read_text())
        for k, v in cfg["files"].items():
            if hashlib.sha256((HOME / k).read_bytes()).hexdigest() != v:
                raise ValueError("文件校验失败 " + k)
        self.paths = json.loads((HOME / "目录.json").read_text())
        self.v = json.loads((HOME / "词表.json").read_text())
        self.t = cfg["threshold"]
        for k, cls in [("seq", PathGRU), ("par", SetGRU)]:
            w = torch.load(HOME / (k + ".pt"), map_location="cpu", weights_only=True)
            if (
                w["vocab"] != self.v
                or list(w["paths"]) != self.paths
                or w.get("threshold", self.t) != self.t
            ):
                raise ValueError(k)
            model = cls(len(self.v) + 2, len(self.paths))
            model.load_state_dict(w["weights"])
            setattr(self, k, model.eval())

    @torch.inference_mode()
    def one(self, text, parts=False):
        if not isinstance(text, str):
            raise TypeError("input 必须为字符串")
        q = encode(text, self.v)
        raw = self.seq.predict(q)
        alt = decode(self.par([q]), self.t)[0]
        clear = gru_clear(clean(text))
        a = (
            alt
            if clear and set(alt) == clear
            else narrow(raw, alt, combinations(text), trust_parallel=True)
        )
        return (raw, alt, a) if parts else [self.paths[i] for i in a]

    def predict(self, texts):
        if isinstance(texts, str):
            return self.one(texts)
        return [self.one(t) for t in texts]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--问题")
    g.add_argument("--jsonl", action="store_true")
    o = p.parse_args()
    torch.set_num_threads(1)
    m = GRUPredictor()
    if o.问题 is not None:
        try:
            print(json.dumps(m.one(o.问题), ensure_ascii=False))
        except (TypeError, ValueError) as e:
            p.error(str(e))
    else:
        bad = False
        for i, line in enumerate(sys.stdin, 1):
            try:
                r = json.loads(line)
                if not isinstance(r, dict) or "input" not in r:
                    raise ValueError("缺少 input")
                out = dict(paths=m.one(r["input"]))
                if "id" in r:
                    out["id"] = r["id"]
            except (TypeError, ValueError) as e:
                bad = True
                out = dict(line=i, error=str(e))
            print(json.dumps(out, ensure_ascii=False), flush=True)
        sys.exit(int(bad))
