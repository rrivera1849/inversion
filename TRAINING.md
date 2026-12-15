# Train a paraphrase inverter

Each example pairs a paraphrase with a known earlier version. Fine-tune Mistral to predict **the original given the paraphrase**. A small adapter learns how to reverse patterns introduced by your paraphraser. Pick a corpus and paraphrasing process that resemble the inputs you expect to receive.

## Install from the repository

```sh
git clone https://github.com/rrivera1849/inversion.git
cd inversion
uv sync --frozen --python 3.12 --extra train --extra raid
```

Use a CUDA GPU with BF16 support for the default trainer. The base is [Mistral-7B-v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3). Obtain any required access through its model page and run `hf auth login` if prompted. The training extra includes PEFT and Accelerate. The optional RAID extra includes the data reader and BLEU scorer. Run commands in this guide from the repository root.

## First check the wiring

```sh
uv run --no-sync train-inverter --debug \
  --train examples/tiny/train.ndjson --valid examples/tiny/valid.ndjson \
  --output runs/tiny
uv run --no-sync invert-paraphrase --model runs/tiny \
  "The performances were excellent, although the plot felt predictable."
```

Debug uses up to eight training pairs and two validation pairs for one epoch with no accumulation. This checks tokenization, optimization, saving and reloading. A model trained on eight examples can give poor answers. Choose a new output directory for each run.

## Bring your own pairs

Use UTF-8 JSONL, one object per line. The example fixtures use the equivalent `.ndjson` extension.

```json
{"source_id":"review-17","paraphrase":"The acting impressed me, but the story was easy to anticipate.","original":"Great cast. I saw the ending coming a mile away."}
```

Start with text you can use. Ask a paraphraser to rewrite each passage while preserving its meaning. Save both sides before editing and remove empty or malformed generations. Keep related documents and their rewrites in the same split. Use `source_id` for variants of one document and `author_id` when author isolation matters. Do not put identifying information in public examples. The trainer rejects overlap in those fields or normalized text across splits. It removes repeated passages and identical pairs within a split. Check counts after filtering.

```sh
uv run --no-sync train-inverter --train my/train.jsonl --valid my/valid.jsonl \
  --output runs/custom --epochs 4 --batch-size 2 --accumulate 8 --lr 2e-5
```

For the original research schema, add `--paraphrase rephrase --original unit`. Use canonical field names with the evaluation script. The adapter directory contains LoRA weights, its base revision and configuration, the tokenizer and `run.json`. Load it with `Inverter.from_pretrained("runs/custom")` in an environment with the training extra. Keep access to the base model.

## Worked example with RAID movie reviews

Use only the public [RAID](https://huggingface.co/datasets/liamdugan/raid) train split. Check upstream terms before use or redistribution. The builder downloads the pinned train CSV (about 11.8 GB), joins each machine paraphrase to its unattacked source using `adv_source_id`, checks model and source IDs, and retains pairs with 40 to 180 words per side. The cap reduces compute and limits what the example tells us about longer passages.

```sh
uv run --no-sync python examples/prepare_raid.py --output data/raid
uv run --no-sync train-inverter --train data/raid/train.jsonl \
  --valid data/raid/valid.jsonl --output runs/reviews
uv run --no-sync python examples/evaluate.py --train data/raid/train.jsonl \
  --valid data/raid/valid.jsonl --adapter runs/reviews --output runs/comparison.json
```

With seed 43 the builder selects 64 validation pairs and then 1,536 training pairs excluding validation sources. It prints counts and SHA-256 checksums. Keep the comparison file private because it includes text. Add `--debug` to the builder or evaluator for smaller checks. The builder still reads the source file to resolve links. The evaluator also loads Reviews and [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2).

On four GPUs, replace the training command above with

```sh
uv run --no-sync torchrun --standalone --nproc-per-node=4 \
  -m paraphrase_inversion.train --train data/raid/train.jsonl \
  --valid data/raid/valid.jsonl --output runs/reviews --batch-size 2 --accumulate 2
```

The effective batch size is 16 in either case. Reduce the per-device batch size and increase accumulation if memory is tight. For example, use a batch of 1 and accumulate 16 on one GPU. The trainer skips pairs longer than `--max-length` (default 1,024 tokens including the complete target). Check the reported counts. Lowering the limit changes the examples.

## What the trainer optimizes

The formatter uses the checkpoint's original instruction, even for machine-written targets. It includes a space after `###Output:`. The target ends in `\n#####\n` and EOS. Prompt and padding positions are masked from the loss. Do not apply another chat template.

```text
[INST] The following passage is a mix of human and machine text, recover the original human text: {paraphrase}[/INST]
###Output: {original}
#####
```

We use the base variant identified by the saved configs and original trainer. The paper names Mistral Instruct and prints a different separator. The tutorial uses all-linear LoRA with rank 32, alpha 64, dropout 0.1, AdamW at 2e-5 and four epochs. It saves the final adapter. Validation loss averages the per-example mean target-token cross-entropy. This walkthrough uses newly selected examples and does not establish the historical training split.

## Reading the comparison

The evaluator compares copying the input, unadapted Mistral, your adapter and the released Reviews model. All three models use a single greedy draw with a 320-token output budget. Corpus SacreBLEU measures recovery of wording on a 0 to 100 scale. Mean cosine between normalized MPNet embeddings of outputs and references measures semantic similarity using up to 384 tokens. Inspect the examples as well as both scores. A high word overlap can coexist with reversed sentiment. The historical model may have seen some of these sources during training. Treat it as a reference point for this illustration.

### What we observed

On one run with the four-GPU command above, all 1,536 training pairs and 64 validation pairs fit the length limit. The two splits had 724 and 63 distinct sources respectively, with no source or normalized passage in common. The trainer took 415 seconds through the last validation pass on four A100 40 GB GPUs. PyTorch reported 17.36 GB peak allocation on the first GPU. These measurements exclude preparing the data and running the separate comparison.

| Method | Corpus BLEU | Mean MPNet cosine |
| --- | ---: | ---: |
| Copy the paraphrase | 27.90 | 0.917 |
| Unadapted Mistral | 21.97 | 0.727 |
| Final LoRA adapter | 35.51 | 0.922 |
| Released Reviews | 42.31 | 0.944 |

The adapter gained 7.61 BLEU over copying and 13.54 over the base. It finished 6.79 points below Reviews. Differences use unrounded scores. The adapter beat copying on sentence BLEU for 45 of 64 pairs, but two outputs lost more than 0.1 cosine similarity relative to copying. None of the generated passages matched its reference exactly. These are illustrative validation results from one seed.

Watch validation loss when choosing your own schedule. Ours fell from 0.682 to 0.678 over the first two epochs, then rose to 0.719 and 0.768 while training loss kept falling. That suggests overfitting. We report the planned final adapter and did not evaluate recovery at earlier epochs.

### Where the method fails

To inspect a failure without sharing any dataset text, run the same comparison on the two synthetic validation examples with your RAID adapter.

```sh
uv run --no-sync python examples/evaluate.py --debug --train examples/tiny/train.ndjson \
  --valid examples/tiny/valid.ndjson --adapter runs/reviews \
  --max-new-tokens 80 --output runs/synthetic.json
```

For the input “Each scene seemed to go on longer than necessary.” we got the following outputs. The adapter excerpt stops after the first sentence.

| Source | Text |
| --- | --- |
| Known original | Every scene felt too long. |
| Copy and unadapted Mistral | Each scene seemed to go on longer than necessary. |
| RAID adapter | I'm not sure what went wrong with this film, but it felt like every scene dragged on way too long but with no real payoff in the end. |
| Released Reviews | 1/10 - A complete waste of time and money! |

The adapter reversed part of the paraphrase but invented an opinion about the ending. Reviews invented a rating. This short fragment falls outside the training length range. Always check what changed, especially with short inputs.
