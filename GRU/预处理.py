import unicodedata

import torch


def clean(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def encode(text, vocab):
    chars = clean(text)
    if not chars:
        raise ValueError("问题不能为空")
    return torch.tensor([vocab.get(c, 1) for c in chars])
