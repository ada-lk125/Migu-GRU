import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

HIDDEN = 64


class PathGRU(nn.Module):
    def __init__(self, n_chars, n_paths):
        super().__init__()
        self.eos = n_paths
        self.bos = n_paths + 1
        # 每个字查一行向量，0 留给补齐。
        self.char_embedding = nn.Embedding(n_chars, HIDDEN, padding_idx=0)
        self.encoder = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
        self.label_embedding = nn.Embedding(n_paths + 2, HIDDEN)
        self.keys = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.query = nn.Linear(HIDDEN, HIDDEN)
        self.energy = nn.Linear(HIDDEN, 1, bias=False)
        self.decoder = nn.GRUCell(2 * HIDDEN, HIDDEN)
        self.output = nn.Linear(HIDDEN, n_paths + 1)

    def start(self, questions):
        lengths = torch.tensor([len(x) for x in questions])
        x = pad_sequence(questions, batch_first=True)
        packed = pack_padded_sequence(
            self.char_embedding(x), lengths, batch_first=True, enforce_sorted=False
        )
        states, hidden = self.encoder(packed)
        states, _ = pad_packed_sequence(states, batch_first=True)
        return hidden[0], (states, self.keys(states), x.ne(0))

    def step(self, previous_label, hidden, memory):
        states, keys, mask = memory
        scores = self.energy(
            torch.tanh(keys + self.query(hidden).unsqueeze(1))
        ).squeeze(-1)
        # 屏蔽填充字符，再按当前解码状态分配注意力。
        attention = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        context = torch.bmm(attention.unsqueeze(1), states).squeeze(1)
        hidden = self.decoder(
            torch.cat((self.label_embedding(previous_label), context), dim=1), hidden
        )
        return self.output(hidden), hidden

    def loss(self, questions, targets):
        hidden, memory = self.start(questions)
        labels = pad_sequence(
            [torch.tensor(t + [self.eos]) for t in targets],
            batch_first=True,
            padding_value=-100,
        )
        previous = torch.full((len(questions),), self.bos)
        outputs = []
        for gold in labels.unbind(dim=1):
            logits, hidden = self.step(previous, hidden, memory)
            outputs.append(logits)
            previous = gold.masked_fill(gold.eq(-100), self.eos)
        return F.cross_entropy(torch.stack(outputs, 1).flatten(0, 1), labels.flatten())

    @torch.no_grad()
    def predict(self, question):
        hidden, memory = self.start([question])
        previous = self.bos
        result = []
        for _ in range(self.eos + 1):
            logits, hidden = self.step(torch.tensor([previous]), hidden, memory)
            # 首步禁止停止，后续只允许更大编号或 EOS。
            if result:
                logits[0, : previous + 1] = -torch.inf
            else:
                logits[0, self.eos] = -torch.inf
            previous = int(logits.argmax(1).item())
            if previous == self.eos:
                break
            result.append(previous)
        return result


class SetGRU(nn.Module):
    def __init__(self, vocab_size, n_paths, bi=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, HIDDEN, padding_idx=0)
        self.encoder = nn.GRU(HIDDEN, HIDDEN, batch_first=True, bidirectional=bi)
        self.head = nn.Linear(HIDDEN * (1 + bi), n_paths)

    def forward(self, questions):
        x = pad_sequence(questions, batch_first=True)
        lengths = torch.tensor([len(q) for q in questions])
        packed = pack_padded_sequence(
            self.embedding(x), lengths, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        return self.head(hidden.transpose(0, 1).flatten(1))


def decode(logits, threshold):
    pred = []
    for p in logits.sigmoid():
        picked = (p >= threshold).nonzero().flatten().tolist()
        pred.append(picked or [int(p.argmax())])
    return pred
