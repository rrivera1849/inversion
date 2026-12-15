"""Invert one passage or stream JSONL with a 'paraphrase' field."""

import argparse
import json
import sys
from itertools import islice

from .inverter import MANIFEST, Inverter


def rows(lines):
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("paraphrase"), str)
                or not row["paraphrase"].strip()
            ):
                raise ValueError("Expected a nonempty string field 'paraphrase'")
            yield row
        except ValueError as exc:
            raise ValueError(f"JSONL line {number}: {exc}") from exc


def stream(engine, records, args):
    opts = dict(max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    while block := list(islice(records, args.batch_size)):
        if not args.luar:
            inversions = engine.invert([row["paraphrase"] for row in block], **opts)
            for row, result in zip(block, inversions, strict=True):
                yield {**row, "inversion": result}
        else:
            for row in block:
                text = row["paraphrase"]
                candidates = engine.generate(text, n=args.luar, seed=args.seed, **opts)
                best = engine.rank(text, candidates)[0]
                yield {**row, "inversion": best.text, "cosine_similarity": best.cosine_similarity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Defaults to standard input")
    parser.add_argument(
        "--model",
        default=MANIFEST["default"],
        help=f"{', '.join(MANIFEST['models'])}, official Hub ID, or local directory",
    )
    parser.add_argument("--device", help="e.g. cuda:0 or cpu")
    parser.add_argument(
        "--jsonl", action="store_true", help="Read JSONL stdin and add inversion to each record"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=544)
    parser.add_argument(
        "--luar", type=int, metavar="N", help="Sample N times and select by LUAR distance"
    )
    parser.add_argument("--seed", type=int, default=43, help="Sampling seed for --luar")
    parser.add_argument(
        "--debug", action="store_true", help="Process up to two records and log to stderr"
    )
    args = parser.parse_args()
    if args.jsonl and args.text is not None:
        parser.error("--jsonl expects stdin only")
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.luar is not None and args.luar < 1):
        parser.error("Sizes must be positive")
    if args.jsonl:
        inputs = rows(sys.stdin)
    else:
        text = args.text if args.text is not None else sys.stdin.read().strip()
        if not text.strip():
            parser.error("Supply a passage or pipe text to stdin")
        inputs = iter([{"paraphrase": text}])
    if args.debug:
        print(f"Loading {args.model}, batch size {args.batch_size}", file=sys.stderr)
        inputs = islice(inputs, 2)
    try:
        engine = Inverter.from_pretrained(args.model, device=args.device)
        for result in stream(engine, inputs, args):
            print(
                json.dumps(result, ensure_ascii=False) if args.jsonl else result["inversion"],
                flush=True,
            )
    except (ValueError, ImportError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
