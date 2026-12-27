"""在现有中文 BGE 上只更新最后两层和分类头；比较原样、按标点并列增强。"""

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from GRU.语义 import load_encoder, check_model
from GRU.训练 import BASE, DEV, ROOT, read, PATHS
from GRU.融合 import mask, decode
from 实验.交叉验证 import truth, report
import torch, json, time, numpy as np
from torch import nn

SEEDS = (42,)  # GPU 资源限制，只对本项做同种子增强对照。
SAVE = ROOT / "结果/回归200/语义微调"


class Adapt(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.body = encoder
        encoder.requires_grad_(False)
        encoder.encoder.layer[-2:].requires_grad_(True)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(512, 80))

    def forward(self, x, m):
        h = self.body(input_ids=x, attention_mask=m).last_hidden_state
        avg = (h * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
        return self.head((h[:, 0] + avg) / 2)


def train(seed, aug):
    t = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tok, encoder = load_encoder()
    net = Adapt(encoder).to("mps")
    train, dev = read(BASE), read(DEV)
    targets = truth(train)
    texts = [q["input"] for q in train]
    if aug:
        # 仅从训练集随机拼接两句不同路径的单项请求，标注并集。固定总更新数。
        ix = np.where(targets.sum(1) == 1)[0]
        a, b = rng.choice(ix, size=(2, 1600))
        diff = (targets[a] != targets[b]).any(1)
        a, b = a[diff][:900], b[diff][:900]
        texts += [texts[i] + "，另外，" + texts[j] for i, j in zip(a, b)]
        targets = np.vstack([targets, targets[a] | targets[b]])
    n = len(texts)
    d = tok(
        texts + [q["input"] for q in dev],
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )
    lens = d.attention_mask.sum(1).numpy()
    y = torch.tensor(targets, dtype=torch.float)
    gold = truth(dev)
    opt = torch.optim.AdamW(
        [
            dict(params=net.body.encoder.layer[-2:].parameters(), lr=4e-5),
            dict(params=net.head.parameters(), lr=0.002),
        ],
        weight_decay=0.01,
    )
    steps = 104 * 5
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / 45, 1) * (0.12 + 0.88 * min(1.0, (steps - i) / (steps - 45)))
    )

    def score(ix):
        w = min(64, max(16, int(np.ceil(lens[ix].max() / 16)) * 16))
        return net(d.input_ids[ix, :w].to("mps"), d.attention_mask[ix, :w].to("mps"))

    for e in range(5):
        net.train()
        order = rng.permutation(n)[: len(train)]
        batches = []
        for b in np.array_split(order, 8):
            batches.extend(np.array_split(b[lens[b].argsort()], 13))
        rng.shuffle(batches)
        for j, idx in enumerate(batches):
            z = score(idx)
            label = y[idx].to("mps")
            zeros = z[:, 0:1] * 0

            def lse(x):
                return torch.logsumexp(torch.cat([x, zeros], 1), 1)

            loss = (lse(z - label * 1000) + lse(-z - (1 - label) * 1000)).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            scheduler.step()
        net.eval()
        with torch.inference_mode():
            p = score(np.arange(n, n + len(dev))).sigmoid().cpu().numpy()
        print(
            "dev",
            seed,
            aug,
            e + 1,
            round(time.time() - t, 1),
            report(gold, mask(decode(p, 0.35))),
            flush=True,
        )
    tag = str(seed) + "-" + str(aug)
    torch.save(
        {k: v.detach().cpu() for k, v in net.named_parameters() if v.requires_grad},
        SAVE / (tag + ".pt"),
    )
    return p


class Predictor:
    def __init__(self, aug=None):
        self.cfg = json.loads((SAVE / "训练.json").read_bytes()) if aug is None else {}
        self.aug = self.cfg["选中"] if aug is None else aug
        self.tok, e = load_encoder()
        self.net = Adapt(e).eval()
        self.states = [
            torch.load(SAVE / f"{s}-{self.aug}.pt", map_location="cpu", weights_only=True)
            for s in SEEDS
        ]

    @torch.inference_mode()
    def scores(self, texts):
        out = []
        for j in range(0, len(texts), 64):
            d = self.tok(
                texts[j : j + 64], padding=True, truncation=True, max_length=64, return_tensors="pt"
            )
            ps = []
            for state in self.states:
                self.net.load_state_dict(state, strict=False)
                ps.append(self.net(d.input_ids, d.attention_mask).sigmoid().numpy())
            out.append(np.mean(ps, 0))
        return np.concatenate(out)

    def __call__(self, texts):
        return [[PATHS[i] for i in row] for row in decode(self.scores(texts), self.cfg["阈值"])]


if __name__ == "__main__":
    SAVE.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    check_model()
    y = truth(read(DEV))
    log = []
    for a in [0, 1]:
        if not all((SAVE / f"{s}-{a}.pt").exists() for s in SEEDS):
            for s in SEEDS:
                train(s, a)
        # 在部署端重算开发得分，保证输出环境一致。
        p = np.asarray([Predictor(a).scores([r["input"] for r in read(DEV)])])
        for t in [0.25, 0.35, 0.45, 0.55]:
            log.append(
                dict(
                    拼接=a,
                    阈值=t,
                    各次=[report(y, mask(decode(v, t))) for v in p],
                    均分判定=report(y, mask(decode(p.mean(0), t))),
                )
            )
        np.save(SAVE / f"开发{a}.npy", p)
    c = min(log, key=lambda l: (-l["均分判定"][0], l["均分判定"][2], l["均分判定"][4]))
    (SAVE / "训练.json").write_text(
        json.dumps(
            dict(选中=c["拼接"], 阈值=c["阈值"], 开发=log, 步数=520, 种子=SEEDS),
            ensure_ascii=False,
            indent=2,
        )
    )
    print(c)
