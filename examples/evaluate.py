"""Compare reconstructions on a paired validation file. Treat the output as private."""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from paraphrase_inversion import Inverter
from paraphrase_inversion.data import check_splits, read_pairs

SEMANTIC = "sentence-transformers/all-mpnet-base-v2"
REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


@torch.inference_mode()
def embeddings(texts, device):
    tok = AutoTokenizer.from_pretrained(SEMANTIC, revision=REVISION)
    model = (
        AutoModel.from_pretrained(SEMANTIC, revision=REVISION, use_safetensors=True)
        .to(device)
        .eval()
    )
    encoded = []
    for i in tqdm(range(0, len(texts), 16), desc="MPNet"):
        inputs = tok(
            texts[i : i + 16], padding=True, truncation=True, max_length=384, return_tensors="pt"
        ).to(device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs.attention_mask.unsqueeze(-1)
        encoded.append(torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1)))
    return torch.cat(encoded).cpu()


def summarize(texts):
    return dict(
        words=statistics.mean(len(t.split()) for t in texts),
        characters=statistics.mean(map(len, texts)),
    )


def decode(model, inputs, args, device):
    start = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inv = Inverter.from_pretrained(model, device=device)
    tok = inv.tokenizer
    avg_tokens = statistics.mean(len(tok.encode(t)) for t in inputs)
    loaded = time.perf_counter()
    outputs = []
    for i in tqdm(range(0, len(inputs), args.batch_size), desc="Decode"):
        outputs.extend(
            inv.invert(
                inputs[i : i + args.batch_size],
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
            )
        )
    if device == "cuda":
        torch.cuda.synchronize()
    times = dict(
        load_seconds=loaded - start,
        decode_seconds=time.perf_counter() - loaded,
        peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        avg_input_tokens=avg_tokens,
        avg_output_tokens=statistics.mean(len(tok.encode(t)) for t in outputs),
    )
    return outputs, times


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--valid", required=True, type=Path)
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        p.error("Sizes must be positive")
    train, valid = read_pairs(args.train), read_pairs(args.valid)
    check_splits(train, valid)
    if args.debug:
        valid = valid[:2]
    source = [r["paraphrase"] for r in valid]
    target = [r["original"] for r in valid]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictions = {"copy": source}
    metrics = {"copy": {}}
    for name, model in [("base", "base"), ("adapter", args.adapter), ("reviews", "reviews")]:
        print(f"Evaluating {name}", flush=True)
        predictions[name], metrics[name] = decode(model, source, args, device)
        print(json.dumps(metrics[name]), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    n = len(target)
    all_vecs = embeddings(target + [t for group in predictions.values() for t in group], device)
    bleu = BLEU(effective_order=True)
    for i, (name, texts) in enumerate(predictions.items(), 1):
        cos = (all_vecs[:n] * all_vecs[i * n : (i + 1) * n]).sum(1)
        metrics[name].update(
            bleu=bleu.corpus_score(texts, [target]).score,
            semantic=cos.mean().item(),
            copies=sum(a == b for a, b in zip(source, texts)),
            empty=sum(not t for t in texts),
            **summarize(texts),
        )
        for row, text, score in zip(valid, texts, cos.tolist()):
            row[name] = dict(
                text=text, cosine=score, bleu=bleu.sentence_score(text, [row["original"]]).score
            )
    report = dict(
        metrics=metrics,
        rows=n,
        reference=summarize(target),
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        bleu_signature=str(bleu.get_signature()),
        encoder=REVISION,
    )
    print(json.dumps(report, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(**report, examples=valid), indent=2) + "\n")


if __name__ == "__main__":
    main()
