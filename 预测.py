"""输入体育问题，输出必须查询的完整路径。原入口默认 A3，双读复查显式指定。"""
import argparse
import json
import sys
import torch


def make(name="A3"):
    if name == "A3":
        from 模型.基准 import Baseline
        return Baseline()
    if name == "双读复查":
        from 模型.双读 import Predictor
        return Predictor()
    raise ValueError(f"当前版本不包含 {name}，历史方案见 README")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--模型", choices=["A3", "双读复查"], default="A3")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--问题")
    src.add_argument("--jsonl", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2 if args.模型 == "双读复查" else 1)
    net = make(args.模型)
    if args.jsonl:
        bad = False
        for i, line in enumerate(sys.stdin, 1):
            try:
                r = json.loads(line)
                if not isinstance(r, dict) or not isinstance(r.get("input"), str):
                    raise ValueError("缺少字符串 input")
                result = dict(id=r.get("id"), paths=net(r["input"]))
            except (TypeError, ValueError) as exc:
                result = dict(line=i, error=str(exc))
                bad = True
            print(json.dumps(result, ensure_ascii=False), flush=True)
        sys.exit(int(bad))
    print(json.dumps(net(args.问题), ensure_ascii=False))
