"""Pair validation shared by the public example and custom data trainer."""

import hashlib
import json
import random


def clean_pairs(rows, original="original", paraphrase="paraphrase"):
    seen = set()
    result = []
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) or not row[k].strip() for k in [original, paraphrase]
        ):
            raise ValueError(f"Missing or empty pair at row {line}")
        pair = {"original": row[original].strip(), "paraphrase": row[paraphrase].strip()}
        keys = {normalize(t) for t in pair.values()}
        if keys & seen or len(keys) < 2:
            continue
        seen.update(keys)
        for key in ("source_id", "author_id"):
            if row.get(key) is not None and str(row[key]).strip():
                pair[key] = str(row[key]).strip()
        result.append(pair)
    if not result:
        raise ValueError("No usable pairs")
    return result


def normalize(text):
    return " ".join(text.casefold().split())


def split_pairs(rows, seed, train_size, valid_size):
    """Exclude validation authors and sources from training."""
    if min(train_size, valid_size) <= 0:
        raise ValueError("Both splits must be nonempty")
    pairs = clean_pairs(rows)
    random.Random(seed).shuffle(pairs)
    valid = pairs[:valid_size]
    blocked = identifiers(valid)
    train = [p for p in pairs[valid_size:] if not identifiers([p]) & blocked][:train_size]
    if len(train) != train_size or len(valid) != valid_size:
        raise ValueError("Too few distinct sources. Reduce the requested sizes.")
    check_splits(train, valid)
    return train, valid


def identifiers(rows):
    return {(k, p[k]) for p in rows for k in ("source_id", "author_id") if k in p}


def check_splits(train, valid):
    def texts(rows):
        return {normalize(p[k]) for p in rows for k in ("original", "paraphrase")}

    if identifiers(train) & identifiers(valid) or texts(train) & texts(valid):
        raise ValueError("Training and validation share text, source_id or author_id")


def read_pairs(path, **columns):
    with open(path, encoding="utf-8") as f:
        return clean_pairs((json.loads(line) for line in f if line.strip()), **columns)


def save_splits(output, train, valid):
    check_splits(train, valid)
    output.mkdir(exist_ok=True, parents=True)
    stats = {}
    for name, rows in (("train", train), ("valid", valid)):
        path = output / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in rows), encoding="utf-8"
        )
        stats[name] = dict(
            rows=len(rows),
            sources=len(identifiers(rows)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    return stats
