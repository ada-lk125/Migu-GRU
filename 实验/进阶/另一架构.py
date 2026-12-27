"""用本机现有 Gemma 4 E2B 指令模型复核中文标签逐字输出与换序选择。"""

import hashlib
from .判读 import Judge, names
from .共用 import WORK, OUT, LAB, js, dump, txt, dev
from .本地问答 import NEW


class GemJudge(Judge):
    def __init__(self):
        from 实验.答案判别 import CACHE, WEIGHTS
        from mlx_lm import load
        import mlx.core as mx

        path = CACHE / "gemma-4-e2b-it-4bit"
        h = hashlib.sha256()
        with (path / "model.safetensors").open("rb") as r:
            for x in iter(lambda: r.read(2**20), b""):
                h.update(x)
        assert h.hexdigest() == WEIGHTS["mlx-community/gemma-4-e2b-it-4bit"][1]
        mx.set_cache_limit(144 * 2**20)
        self.m, self.t = load(str(path))
        self.mx = mx
        self.cache = {}
        self.lm = self.m.language_model
        self.voc = [self.enc(s) for s in names()]
        self.letters = [self.enc(x)[0] for x in "ABCDEFGHIJKLMNOP"]
        assert all(len(self.enc(x)) == 1 for x in "ABCDEFGHIJKLMNOP,")
        self.sep = self.enc(",")[0]
        # 对话收尾按生成配置与模板中的回合结束符精确匹配。
        turn = self.enc("<turn|>")
        assert len(turn) == 1 and turn[0] in js(path / "generation_config.json")["eos_token_id"]
        self.end = turn[0]

    def tokens(self, prompt, msg):
        txt = self.t.apply_chat_template(
            [{"role": "system", "content": prompt}, {"role": "user", "content": msg}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        assert txt.endswith("<|turn>model\n")
        return self.enc(txt)

    def project(self, h):
        lm = self.lm
        z = lm.model.embed_tokens.as_linear(h) if lm.tie_word_embeddings else lm.lm_head(h)
        cap = lm.final_logit_softcapping
        if cap is not None:
            z = self.mx.tanh(z / cap) * cap
        return z

    def update(self, cache, tok, emit=True):
        mx = self.mx
        h = self.lm.model(mx.array([tok]), cache=cache)
        if not emit:
            mx.eval([v.state for v in cache])
            return
        return self.project(h[:, -1])[0].astype(mx.float32)


def check(m):
    from .判读 import task, request
    from .问法 import prompt, msg
    import numpy as np

    rows = txt(dev())
    items = []
    for t in (task("直出", True), prompt("生成", True)):
        # 只在开发核对。无缓存的整段输入和有缓存的逐条输入都需要返回相同选择。
        m.cache.clear()
        for u in (rows[1], rows[11]):
            a = m.direct(t, request(u))
            b = m.direct(t, request(u), True)
            z = m.direct(t, request(u))
            print("同题核查", a["路径"], b["路径"], z["路径"], flush=True)
            assert a["路径"] == z["路径"]
            items.append(dict(复用=a["路径"], 单条=b["路径"], 再问=z["路径"]))
    dump(OUT / "Gemma缓存核查.json", items)


if __name__ == "__main__":
    from .问法 import run
    import sys

    m = GemJudge()
    check(m)
    run(m, "G", sys.argv[1:])
