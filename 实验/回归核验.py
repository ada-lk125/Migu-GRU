"""检验开发推理与折外校准的接口，不依赖历史题的参考答案。"""

import time, json
import numpy as np, torch
from 实验.回归方案 import read, DEV, OUT, truth, report, arr, runlight, Pipeline, make
from 实验.回归200 import dump


def check():
    torch.set_num_threads(1)
    texts = [r["input"] for r in read(DEV)]
    gold = truth(read(DEV))
    plan = json.loads((OUT / "选择.json").read_bytes())
    t = time.perf_counter()
    pipe = Pipeline(True)
    from 实验.语义微调 import Predictor

    pipe.tuned = Predictor()
    elapsed = time.perf_counter() - t
    z = runlight(texts, plan, cache=pipe)
    for k, rows in z.items():
        actual = report(gold, arr(rows).astype(bool))
        ref = plan["开发"][k]["成绩"]
        print(k, actual, ref)
        assert actual == ref

    def test(engine, goal, gpu=False):
        qs = texts[:12]
        for i, q in enumerate(qs[:3]):
            assert set(engine([q])[0]) == set(goal[i])
        times = []
        for _ in range(2):
            for i, q in enumerate(qs):
                if gpu:
                    torch.mps.synchronize()
                t = time.perf_counter()
                p = engine([q])[0]
                if gpu:
                    torch.mps.synchronize()
                times.append(1000 * (time.perf_counter() - t))
                assert set(p) == set(goal[i]), (i, p, goal[i])
        return dict(原始毫秒=times, P50=float(np.median(times)), P95=float(np.percentile(times, 95)))

    a = time.perf_counter()
    a3 = make("A3")
    ats = time.perf_counter() - a
    result = {
        "设备": "Apple M4，A3 单线程 CPU，Granite 在 MPS，其余单线程 CPU",
        "题目": "开发前12，前3预热，逐题2轮，内存常驻，含文本处理和路径转换",
        "加载秒": {"A3": ats, "综合融合": elapsed},
    }
    result["A3"] = test(a3, z["A3"])
    result["综合融合"] = test(
        lambda txt: runlight(txt, plan, "综合融合", pipe)["综合融合"], z["综合融合"], True
    )
    from 实验.回归方案 import convert, getsetting
    from 实验.多选 import make as parallel

    result["路径融合"] = test(
        lambda txt: runlight(txt, plan, "路径融合", pipe)["路径融合"], z["路径融合"], True
    )
    result["微调BGE"] = test(pipe.tuned, z["微调BGE"])
    c, t = getsetting(plan["开发"]["Granite"])
    result["Granite"] = test(lambda txt: convert(pipe.ibm.components(txt)[c], t), z["Granite"], True)
    for name in ["关键词", "轻量", "候选", "并行GRU"]:
        model = parallel() if name == "并行GRU" else make(name)
        dev = model(texts)
        assert report(gold, arr(dev).astype(bool)) == plan["开发"][name]["成绩"], name
        result[name] = test(model, dev)
    dump(OUT / "单题耗时.json", result)
    print("逐项与整批一致", result["综合融合"]["P50"], result["综合融合"]["P95"])


if __name__ == "__main__":
    check()
