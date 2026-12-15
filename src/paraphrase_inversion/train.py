"""Train an all-linear LoRA adapter from paired JSONL on one or more GPUs."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import check_splits, read_pairs
from .inverter import MANIFEST, STOP, Inverter, load_model, prompt


def encode(pair, tokenizer, limit):
    # Tokenize the prefix exactly as during generation, including its trailing space.
    prefix = tokenizer.encode(prompt(pair["paraphrase"]))
    answer = tokenizer.encode(pair["original"] + STOP, add_special_tokens=False)
    answer.append(tokenizer.eos_token_id)
    if len(prefix) + len(answer) > limit:
        return None
    return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}


def collate(rows, pad):
    width = max(len(r["input_ids"]) for r in rows)

    def padded(row, key, fill):
        return row[key] + [fill] * (width - len(row[key]))

    return {
        "input_ids": torch.tensor([padded(r, "input_ids", pad) for r in rows]),
        "labels": torch.tensor([padded(r, "labels", -100) for r in rows]),
        "attention_mask": torch.tensor(
            [[int(i < len(r["input_ids"])) for i in range(width)] for r in rows]
        ),
    }


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--valid", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--original", default="original", help="Target column")
    p.add_argument("--paraphrase", default="paraphrase", help="Input column")
    p.add_argument("--batch-size", type=int, default=2, help="Per GPU")
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--seed", type=int, default=43)
    p.add_argument(
        "--debug",
        action="store_true",
        help="Use up to 8 train and 2 validation pairs for one epoch",
    )
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.accumulate, a.max_length, a.lr) <= 0:
        p.error("Training sizes and learning rate must be positive")
    if a.debug:
        a.epochs = 1
        a.accumulate = 1
    return a


def main():
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    from peft import LoraConfig, get_peft_model

    a = arguments()
    started = time.perf_counter()
    accelerator = Accelerator(
        gradient_accumulation_steps=a.accumulate,
        mixed_precision="bf16" if a.precision == "bf16" else "no",
    )
    set_seed(a.seed)
    log = accelerator.print
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError("Use an empty output directory")
    columns = dict(original=a.original, paraphrase=a.paraphrase)
    train, valid = (read_pairs(p, **columns) for p in (a.train, a.valid))
    check_splits(train, valid)
    if a.debug:
        train, valid = train[:8], valid[:2]
    log(
        f"Loading base on {accelerator.num_processes} process(es), {len(train)} train, {len(valid)} validation"
    )
    base, tok = load_model("base", accelerator.device, a.precision)
    if a.max_length > base.config.max_position_embeddings:
        raise ValueError("Maximum length exceeds model context")

    def loader(rows, shuffle):
        items = [encode(p, tok, a.max_length) for p in rows]
        kept = [x for x in items if x is not None]
        log(f"Kept {len(kept)} / {len(rows)} pairs within {a.max_length} tokens")
        if not kept:
            raise ValueError("No examples within token limit")
        return DataLoader(
            kept,
            batch_size=a.batch_size,
            shuffle=shuffle,
            collate_fn=lambda batch: collate(batch, tok.pad_token_id),
        )

    train_dl, valid_dl = loader(train, True), loader(valid, False)
    config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.1,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
        revision=MANIFEST["base"]["revision"],
    )
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.config.use_cache = False
    model = get_peft_model(base, config)
    if accelerator.is_main_process:
        model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=a.lr)
    model, optimizer, train_dl, valid_dl = accelerator.prepare(model, optimizer, train_dl, valid_dl)
    steps = 0
    history = []
    for epoch in range(a.epochs):
        model.train()
        bar = tqdm(train_dl, desc=f"Epoch {epoch + 1}", disable=not accelerator.is_main_process)
        loss_sum = torch.zeros(2, device=accelerator.device)
        for batch in bar:
            with accelerator.accumulate(model):
                loss = model(**batch).loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(params, 1.0)
                    steps += 1
                optimizer.step()
                optimizer.zero_grad()
            loss_sum[0] += loss.detach()
            loss_sum[1] += 1
            bar.set_postfix(step=steps, loss=round(loss.item(), 4))
        total = accelerator.reduce(loss_sum, reduction="sum")
        model.eval()
        validation = []
        with torch.no_grad():
            for batch in valid_dl:
                logits = model(**batch).logits[:, :-1].float()
                labels = batch["labels"][:, 1:]
                tokens = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), labels, reduction="none"
                )
                per_example = tokens.sum(1) / (labels != -100).sum(1)
                validation.append(accelerator.gather_for_metrics(per_example))
        val = torch.cat(validation).mean()
        if not torch.isfinite(val):
            raise FloatingPointError("Non-finite validation loss")
        history.append(
            dict(
                epoch=epoch + 1,
                step=steps,
                train_loss=(total[0] / total[1]).item(),
                valid_loss=val.item(),
                seconds=time.perf_counter() - started,
            )
        )
        log(json.dumps(history[-1]))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        adapter = accelerator.unwrap_model(model)
        adapter.config.use_cache = True
        adapter.save_pretrained(a.output, safe_serialization=True)
        tok.save_pretrained(a.output)
        settings = {k: v for k, v in vars(a).items() if k not in ("train", "valid", "output")}
        report = dict(
            base=MANIFEST["base"],
            settings=settings,
            world_size=accelerator.num_processes,
            history=history,
            peak_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None,
        )
        (a.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        # Keep validation content out of the saved portable adapter.
        demo = "The performances were excellent, although the plot felt predictable."
        log(json.dumps(dict(example=Inverter(adapter, tok).invert(demo, max_new_tokens=80))))
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
