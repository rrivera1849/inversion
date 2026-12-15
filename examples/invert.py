"""Run on synthetic passages. No input text is sent to a generation API."""

import argparse
import json
import time

import torch

from paraphrase_inversion import Inverter

TEXT = "The performances were excellent, although the plot felt predictable."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="reviews")
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--luar", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    start = time.perf_counter()
    inverter = Inverter.from_pretrained(args.model)
    loaded = time.perf_counter()
    result = inverter.invert(args.text)
    if not result:
        raise RuntimeError("Empty inversion")
    print(
        json.dumps(
            dict(
                model=args.model,
                input=args.text,
                result=result,
                load_seconds=loaded - start,
                seconds=time.perf_counter() - loaded,
                peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
            )
        )
    )
    if args.luar:
        draws = inverter.generate(
            args.text, n=2 if args.debug else 8, temperature=0.7, top_p=0.9, seed=43
        )
        ranked = inverter.rank(args.text, draws)
        print(json.dumps(dict(first=draws[0], ranked=[vars(row) for row in ranked])))


if __name__ == "__main__":
    main()
