import json

import pytest

from paraphrase_inversion import RankedCandidate, cli


class Engine:
    def invert(self, texts, **kw):
        return [s.upper() for s in texts]


def test_jsonl(monkeypatch, capsys):
    monkeypatch.setattr(cli.Inverter, "from_pretrained", lambda *a, **kw: Engine())
    monkeypatch.setattr("sys.argv", ["invert-paraphrase", "--jsonl", "--batch-size", "1"])
    monkeypatch.setattr("sys.stdin", iter(['{"id":3,"paraphrase":"abc"}', '{"paraphrase":"ok"}']))
    cli.main()
    assert list(map(json.loads, capsys.readouterr().out.splitlines())) == [
        {"id": 3, "paraphrase": "abc", "inversion": "ABC"},
        {"paraphrase": "ok", "inversion": "OK"},
    ]


@pytest.mark.parametrize("s", ["not-json", "{}", "[]", '{"paraphrase":" "}'])
def test_invalid_records(s):
    with pytest.raises(ValueError, match="line 1"):
        list(cli.rows([s]))


def test_ranked_stream(monkeypatch, capsys):
    class RankedEngine:
        def generate(self, text, **kw):
            assert kw["n"] == 2 and kw["seed"] == 13
            return [text, "another"]

        def rank(self, text, candidates):
            assert candidates == [text, "another"]
            return [RankedCandidate("another", 0.2), RankedCandidate(text, 1.0)]

    monkeypatch.setattr(cli.Inverter, "from_pretrained", lambda *a, **kw: RankedEngine())
    monkeypatch.setattr("sys.argv", ["invert-paraphrase", "--jsonl", "--luar", "2", "--seed", "13"])
    monkeypatch.setattr("sys.stdin", iter(['{"id":4,"paraphrase":"a"}']))
    cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "id": 4,
        "paraphrase": "a",
        "inversion": "another",
        "cosine_similarity": 0.2,
    }
