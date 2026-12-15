"""Build original/paraphrase pairs from the public RAID train split only."""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from paraphrase_inversion.data import save_splits, split_pairs

REVISION = "865cac74188466cb0c3b7574a10204007b57a459"
COLUMNS = ["domain", "attack", "model", "id", "source_id", "adv_source_id", "generation"]


def batches(arrow_dir):
    import pyarrow as pa
    import pyarrow.csv as csv

    if arrow_dir:
        paths = sorted(arrow_dir.glob("raid-train-*.arrow"))
        if len(paths) != 24:
            raise ValueError("Expected the 24 cached train shards for the pinned revision")
        for path in tqdm(paths, desc="RAID train"):
            with pa.memory_map(str(path)) as f:
                yield from pa.ipc.open_stream(f)
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "liamdugan/raid", "train.csv", revision=REVISION, repo_type="dataset"
        )
        yield from tqdm(
            csv.open_csv(
                path,
                parse_options=csv.ParseOptions(newlines_in_values=True),
                convert_options=csv.ConvertOptions(
                    column_types=dict.fromkeys(COLUMNS, pa.string()), include_columns=COLUMNS
                ),
            ),
            desc="RAID train",
        )


def review_rows(arrow_dir):
    import pyarrow as pa
    import pyarrow.compute as pc

    for b in batches(arrow_dir):
        mask = pc.and_(pc.equal(b["domain"], "reviews"), pc.not_equal(b["model"], "human"))
        mask = pc.and_(mask, pc.is_in(b["attack"], value_set=pa.array(["none", "paraphrase"])))
        yield from b.select(COLUMNS).filter(mask).to_pylist()


def join_pairs(rows):
    originals, attacks = {}, []
    for row in rows:
        if row["domain"] != "reviews" or row["model"] == "human":
            continue
        if row["attack"] == "none":
            originals[row["id"]] = row
        elif row["attack"] == "paraphrase":
            attacks.append(row)
    for row in attacks:
        original = originals[row["adv_source_id"]]
        if original["model"] != row["model"] or original["source_id"] != row["source_id"]:
            raise ValueError("Inconsistent attack linkage")
        yield dict(
            original=original["generation"],
            paraphrase=row["generation"],
            source_id=original["source_id"] or original["id"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arrow-dir", type=Path, help="Optional local RAID train Arrow cache")
    parser.add_argument("--train-size", type=int, default=1536)
    parser.add_argument("--valid-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    pairs = list(join_pairs(review_rows(args.arrow_dir)))
    # Bound passage length for an economical tutorial, before choosing any splits.
    pairs = [
        p for p in pairs if all(40 <= len(p[k].split()) <= 180 for k in ("original", "paraphrase"))
    ]
    print(f"{len(pairs)} machine pairs between 40 and 180 words per side")
    train, valid = split_pairs(
        pairs, args.seed, 8 if args.debug else args.train_size, 2 if args.debug else args.valid_size
    )
    stats = save_splits(args.output, train, valid)
    print(json.dumps(dict(revision=REVISION, seed=args.seed, **stats), indent=2))


if __name__ == "__main__":
    main()
