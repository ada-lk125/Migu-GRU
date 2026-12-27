"""取开发阶段最后一次完成的筛选。跑回归之前固化参数，不读测试答案。"""

import sys
from .共用 import WORK, OUT, js, dump, sha
from .执行 import lock

METHODS = {
    "联合版": "整合-4-互审",
    "上轮三路": "三路",
    "A3": "A3",
    "联合加复查": "整合-4-互审保",
    "复核联合": "新标-4-互审",
    "分类融合": "整合",
    "合读GRU": "合读-清-协同",
    "中文编码器": "中文-清-全",
    "同法补样": "三路补",
    "4B指引": "直用4专项生成",
    "4B直出": "直用4直出示例",
    "4B选项": "直用4选择",
    "关键词": "关键词",
}


def plan():
    path = WORK / "进阶联判.json"
    s = js(path)
    assert s["排序"][0] == METHODS["联合版"]
    assert len(s["排序"]) == 224 and s["留组选择合计"] == 87
    cfg = {nm: s["设置"][k] for nm, k in METHODS.items()}
    return dict(
        设置=cfg,
        来源=METHODS,
        开发首选="联合版",
        次对照="上轮三路",
        次对照简称="三路",
        展示=list(cfg),
        方法=[nm for nm in cfg if nm != "上轮三路"],
        表名="体育问题维度选择  ·  原 200 题同题复测",
        对照说明="改对和改错均按同一题与上轮三路对比。原来的 200 题已分析过，只反映本批题的变化。",
        分组说明="新组合按原 9,896 条训练集统计。去近似沿用上轮标记，剔除与当时训练或开发集疑似相似的题。",
        方法说明="联合版在开发题上选定，合并分类器和本地千问 4B 的三种判断。加复查版另用 A3。复核联合用另一批复核标签。",
        开发快照=sha(path),
    )


def check():
    from .复现 import check

    q = plan()
    check("全流程", q["设置"])


def freeze():
    from .共用 import dev

    q = plan()
    checked = js(OUT / "开发复现全流程.json")
    assert list(q["展示"]) == list(checked) and all(c["整题重现"] == len(dev()) for c in checked.values())
    snap = js(WORK / "进阶联判.json")
    assert not (OUT / "版本锁.json").exists()
    dump(OUT / "开发筛选.json", snap)
    assert sha(OUT / "开发筛选.json") == q["开发快照"]
    lock(q)


if __name__ == "__main__":
    if sys.argv[1] == "核对":
        check()
    elif sys.argv[1] == "锁定":
        freeze()
    else:
        raise SystemExit("核对或锁定")
