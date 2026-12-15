import sys
from types import SimpleNamespace

import pytest
import torch

from paraphrase_inversion import Inverter
from paraphrase_inversion.data import check_splits, clean_pairs, split_pairs
from paraphrase_inversion.inverter import MANIFEST, STOP, order_candidates, prompt, resolve


def test_prompt():
    assert prompt("test") == (
        "[INST] The following passage is a mix of human and machine text, "
        "recover the original human text: test[/INST]\n###Output: "
    )
    with pytest.raises(ValueError):
        prompt(" ")


def test_checkpoints():
    assert len(MANIFEST["models"]) == 4
    for name, entry in MANIFEST["models"].items():
        assert resolve(name) == resolve(entry["id"]) == (entry["id"], entry["revision"])
        assert len(entry["revision"]) == 40


def test_rank():
    vecs = torch.tensor([[1.0, 0], [1.0, 0], [-1.0, 0], [0.0, 1], [0.0, 1]])
    assert [r.text for r in order_candidates("abcd", vecs)] == list("bcda")


def test_pair_cleaning_and_groups():
    rows = [dict(x=f"in {i}", y=f"out {i}", source_id=i // 2, author_id=i // 3) for i in range(50)]
    data = clean_pairs(rows + rows, original="y", paraphrase="x")
    assert len(data) == 50
    a, b = split_pairs(data, 43, 15, 3)
    assert (a, b) == split_pairs(data, 43, 15, 3)
    check_splits(a, b)
    for k in ("author_id", "source_id", "paraphrase", "original"):
        with pytest.raises(ValueError):
            check_splits(a, [{**b[0], k: a[0][k]}])
    with pytest.raises(ValueError):
        clean_pairs([{"original": "", "paraphrase": "yes"}])


class Batch(dict):
    def to(self, device):
        return self

    __getattr__ = dict.__getitem__


class FakeTokenizer:
    pad_token_id = 0

    def __call__(self, texts, **kw):
        return Batch(input_ids=torch.ones(len(texts), 2, dtype=torch.long))

    def batch_decode(self, tokens, **kw):
        return [str(int(t[0])) + STOP + "ignored" for t in tokens]


def test_batch_and_generation(monkeypatch):
    calls = []

    def generate(input_ids, **kwargs):
        assert kwargs["stop_strings"] == [STOP]
        i = len(calls)
        calls.extend(input_ids)
        return torch.cat([input_ids, torch.arange(i, len(calls))[:, None]], dim=1)

    model = SimpleNamespace(
        device=torch.device("cpu"),
        config=SimpleNamespace(max_position_embeddings=600),
        generate=generate,
    )
    engine = Inverter(model, FakeTokenizer())
    monkeypatch.setitem(sys.modules, "einops", None)
    assert engine.invert("a") == "0"
    assert engine.invert(["a", "b", "c"], batch_size=2) == ["1", "2", "3"]
    assert engine.generate("a", n=2, seed=3) == ["4", "5"]
    assert engine._ranker is None
    with pytest.raises(ValueError):
        engine.invert("a", max_new_tokens=600)


def test_author_ids_survive_csv_whitespace():
    train = clean_pairs([dict(original="a", paraphrase="b", author_id=" 37 ")])
    valid = clean_pairs([dict(original="c", paraphrase="d", author_id=37)])
    with pytest.raises(ValueError, match="author_id"):
        check_splits(train, valid)


def test_cleanup_preserves_distinct_paragraphs():
    from paraphrase_inversion.inverter import clean_output

    p = "The park is quiet."
    loop = "\n\n".join([p] * 3)
    assert clean_output(loop) == p
    assert clean_output(loop + "\n\nThe p") == p
    assert clean_output(loop + "\n\nNew ending.") == loop + "\n\nNew ending."
    assert clean_output(p + "\n\n" + p) == p + "\n\n" + p
    assert clean_output(p + STOP + "ignored") == p
