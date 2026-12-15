import pytest
import torch

from examples.prepare_raid import join_pairs
from paraphrase_inversion.inverter import STOP, prompt
from paraphrase_inversion.train import collate, encode


class Tokenizer:
    eos_token_id = 0

    def encode(self, s, add_special_tokens=True):
        return ([1] if add_special_tokens else []) + list(s.encode())


def test_training_direction_mask_and_padding():
    tok = Tokenizer()

    def sample(t):
        return encode({"paraphrase": "source", "original": t}, tok, 512)

    x, y = sample("target"), sample("short")
    n = len(tok.encode(prompt("source")))
    assert x["labels"][:n] == [-100] * n
    assert x["labels"][n:] == list(("target" + STOP).encode()) + [0]
    assert x["input_ids"][:n] == tok.encode(prompt("source"))
    assert encode({"paraphrase": "source", "original": "target"}, tok, 5) is None
    batch = collate([x, y], 0)
    assert torch.equal(batch["attention_mask"][:, -1], torch.tensor([1, 0]))
    assert batch["labels"][1, -1] == -100


def test_raid_join():
    example = dict(
        domain="reviews",
        model="machine",
        source_id="group",
        attack="none",
        generation="original",
        id="one",
    )
    para = dict(example, id="two", attack="paraphrase", generation="changed", adv_source_id="one")
    assert list(join_pairs([para, example, dict(para, model="human")])) == [
        {"original": "original", "paraphrase": "changed", "source_id": "group"}
    ]
    with pytest.raises(ValueError):
        list(join_pairs([example, dict(para, source_id="other")]))
