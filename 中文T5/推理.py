from pathlib import Path

import torch
from torch import nn
from transformers import BertTokenizer, T5ForConditionalGeneration

from GRU.补选 import clean, combinations

MAX_COUNT = 4


def pack(tokenizer, encoded, group, device):
    parts = [{key: values[i] for key, values in encoded.items()} for i in group]
    return tokenizer.pad(parts, return_tensors="pt").to(device)


def encode(tok, rows):
    return tok(
        [clean(r["input"]) for r in rows],
        padding=False,
        truncation=True,
        max_length=256,
        return_token_type_ids=False,
    )


def count_input(hidden, attention):
    mask = attention.unsqueeze(-1)
    return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)


@torch.inference_mode()
def predict(model, head, tok, rows, device, confidence):
    model.eval()
    head.eval()
    tokens = tok.convert_tokens_to_ids([f"extra{i}" for i in range(80)])
    lookup = {token: i for i, token in enumerate(tokens)}
    assert len(lookup) == len(tokens) and tok.unk_token_id not in lookup
    end = tok.sep_token_id
    results = []
    for start in range(0, len(rows), 16):
        group = rows[start : start + 16]
        batch = pack(tok, encode(tok, group), range(len(group)), device)
        enc = model.encoder(**batch)
        probability = (
            head(count_input(enc.last_hidden_state, batch["attention_mask"]))
            .softmax(1)
            .cpu()
        )
        values, indices = probability.max(1)
        estimates = [
            c + 1 if p >= confidence else 1
            for p, c in zip(values.tolist(), indices.tolist())
        ]

        def allowed(batch_id, prefix, estimates=estimates):
            current = prefix.tolist()[1:]
            if any(item in (end, tok.pad_token_id) for item in current):
                return [end]
            if len(current) >= estimates[batch_id]:
                return [end]
            offset = lookup[current[-1]] + 1 if current else 0
            # Leave enough larger indices available for the remaining paths.
            unused = estimates[batch_id] - len(current) - 1
            return tokens[offset : len(tokens) - unused]

        gen = model.generate(
            encoder_outputs=enc,
            attention_mask=batch["attention_mask"],
            max_new_tokens=MAX_COUNT + 1,
            eos_token_id=end,
            pad_token_id=tok.pad_token_id,
            prefix_allowed_tokens_fn=allowed,
            num_beams=1,
            do_sample=False,
        )
        for target, raw in zip(estimates, gen.tolist()):
            labels = [lookup[i] for i in raw[1:] if i in lookup]
            assert len(labels) == target and labels == sorted(set(labels))
            results.append(labels)
    return results


@torch.inference_mode()
def support_pairs(rows, model, tokenizer, device):
    chosen = {}
    requests = [
        (i, row, list(pairs[0]))
        for i, row in enumerate(rows)
        if len(pairs := combinations(row["input"])) == 1
    ]
    if not requests:
        return chosen
    tokens = tokenizer.convert_tokens_to_ids([f"extra{i}" for i in range(80)])
    token_ids = torch.tensor(tokens, device=device)
    for start in range(0, len(requests), 16):
        items = requests[start : start + 16]
        batch = pack(
            tokenizer,
            encode(tokenizer, [row for _, row, _ in items]),
            range(len(items)),
            device,
        )
        decoder = torch.tensor(
            [
                [model.config.decoder_start_token_id, tokens[labels[0]]]
                for _, _, labels in items
            ],
            device=device,
        )
        prediction = model(**batch, decoder_input_ids=decoder).logits
        logits = prediction.index_select(-1, token_ids).cpu()
        for j, (i, _, labels) in enumerate(items):
            first, second = labels
            initial = int((logits[j, 0] > logits[j, 0, first]).sum().item()) + 1
            subsequent = (
                int((logits[j, 1, first + 1 :] > logits[j, 1, second]).sum().item()) + 1
            )
            chosen[i] = (labels, initial, subsequent)
    return chosen


def components():
    folder = Path(__file__).parent
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = BertTokenizer.from_pretrained(folder / "权重", local_files_only=True)
    model = (
        T5ForConditionalGeneration.from_pretrained(
            folder / "权重", local_files_only=True
        )
        .to(device)
        .eval()
    )
    head = nn.Linear(model.config.d_model, MAX_COUNT).to(device)
    head.load_state_dict(
        torch.load(folder / "数量预测.pt", map_location=device, weights_only=True)
    )

    return tok, device, model, head


def predictor(extra=None):
    tok, device, model, head = components()
    if extra:
        head.load_state_dict(
            torch.load(extra / "t5.pt", map_location=device, weights_only=True)
        )

    def run(texts):
        rows = [dict(input=t) for t in texts]
        pred = predict(model, head, tok, rows, device, 0.5)
        for i, (labels, a, b) in support_pairs(rows, model, tok, device).items():
            if set(pred[i]) <= set(labels) and max(a, b) <= 16:
                pred[i] = labels
        return pred

    return run
