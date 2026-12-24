from pathlib import Path

import torch
from transformers import BertForSequenceClassification, BertTokenizer

from GRU.模型 import decode
from GRU.补选 import clean, combinations, narrow


def components():
    folder = Path(__file__).with_name("权重")
    tok = BertTokenizer.from_pretrained(folder, local_files_only=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = (
        BertForSequenceClassification.from_pretrained(folder, local_files_only=True)
        .to(device)
        .eval()
    )

    return tok, device, net


def predictor(extra=None):
    tok, device, net = components()
    if extra:
        net.classifier.load_state_dict(
            torch.load(extra / "bert.pt", map_location=device, weights_only=True)
        )

    @torch.inference_mode()
    def run(texts):
        out = []
        for i in range(0, len(texts), 24):
            chunk = texts[i : i + 24]
            x = tok(
                [clean(t) for t in chunk],
                padding=True,
                max_length=256,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            for s, ids in zip(chunk, decode(net(**x).logits.cpu(), 0.65)):
                out.append(narrow(ids, [], combinations(s)))
        return out

    return run
