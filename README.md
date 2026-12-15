# Paraphrase inversion

Recover original text from an LLM paraphrase by generating a plausible reconstruction. Run a pretrained Mistral model, optionally rank several reconstructions with LUAR, or [train an inverter on your own text pairs](TRAINING.md).

This is the implementation for [Mitigating Paraphrase Attacks on Machine-Text Detection via Paraphrase Inversion](https://aclanthology.org/2025.findings-acl.227/) (Findings of ACL 2025). The paper studies how reconstructing text before machine-text detection can help when a passage has been paraphrased. This release focuses on the inverter. It omits the original experimental datasets and full detector pipeline.

## Invert a passage

With Python 3.10 to 3.13 and Git installed, run

```sh
pip install "git+https://github.com/rrivera1849/inversion.git"
```

```python
from paraphrase_inversion import Inverter

inverter = Inverter.from_pretrained("rrivera1849/invert-paraphrase-reviews")
text = "The performances were excellent, although the plot felt predictable."
print(inverter.invert(text))
```

In a clean install on an A100 40 GB, this example returned “The acting was great, but the story felt predictable.” The first generation took 5.0 seconds after loading. PyTorch reported 14.51 GB of peak allocated GPU memory. Loading the cached checkpoint from shared storage took another 51.8 seconds. Hardware, storage and passage length affect these measurements.

The first call downloads about 14.5 GB of weights. The loader uses CUDA with FP16 if available and falls back to CPU with FP32. CPU inference needs more than 29 GB of RAM and can be slow. If you run out of memory, reduce `batch_size` to 1, shorten the passage or reduce `max_new_tokens`. The model itself must still fit. No generation API is involved.

Pass a list to `inverter.invert(["First passage.", "Another passage."])` for ordered batch results. The default is one greedy reconstruction per passage, up to 544 new tokens. If the entire output loops over a single paragraph at least three times, the library keeps one copy. Output can copy the input or invent details. It cannot establish the exact original wording, authorship or whether someone used an AI tool.

## Choose a checkpoint

Use the short name or full Hub ID in Python or with `--model`. A full paragraph is usually a better starting point than a fragment. In our checks the Abstracts model returned a generic outline for a single sentence, and Reddit Human repeated a sentence until the length limit. Choose based on the likely original source.

- `reviews` (default) · Machine-written movie reviews · [rrivera1849/invert-paraphrase-reviews](https://huggingface.co/rrivera1849/invert-paraphrase-reviews)
- `abstracts` · Machine-written scientific abstracts · [rrivera1849/invert-paraphrase-abstracts](https://huggingface.co/rrivera1849/invert-paraphrase-abstracts)
- `reddit` · Machine-generated replies · [rrivera1849/invert-paraphrase-reddit](https://huggingface.co/rrivera1849/invert-paraphrase-reddit)
- `reddithuman` · Human-written comments · [rrivera1849/invert-paraphrase-reddithuman](https://huggingface.co/rrivera1849/invert-paraphrase-reddithuman)

[models.json](src/paraphrase_inversion/models.json) contains the checkpoint revisions, source types, code URL and paper DOI. The loader pins those revisions. For a local model or a trained adapter, pass its directory instead.

## Command line and JSONL

```sh
invert-paraphrase "The performances were excellent, although the plot felt predictable."
echo 'I liked the acting but the ending was predictable.' | invert-paraphrase
echo '{"id":"a","paraphrase":"I liked the acting but the ending was predictable."}' | invert-paraphrase --jsonl --batch-size 1
```

The last command produced an exact copy on our run.

```json
{"id":"a","paraphrase":"I liked the acting but the ending was predictable.","inversion":"I liked the acting but the ending was predictable."}
```

With `--jsonl`, send one object per line on stdin. Each needs a nonempty string field called `paraphrase`. Stdout preserves input order and fields, adding or replacing `inversion` and, for ranked results, `cosine_similarity`. Use `--debug` to process up to two records. Use `invert-paraphrase --help` for device, length and sampling options.

## How do I choose among several inversions?

For optional stylistic ranking, install the extra dependency with `pip install "einops>=0.8"`. Continue the Python example above.

```python
candidates = inverter.generate(text, n=8, temperature=0.7, top_p=0.9, seed=43)
ranked = inverter.rank(text, candidates, method="luar")
print(candidates[0])
print(ranked[0].text, ranked[0].cosine_similarity)
```

The CLI equivalent is `invert-paraphrase --luar 8 --seed 43 "Your passage here."`. Ranking loads the pinned [rrivera1849/LUAR-CRUD](https://huggingface.co/rrivera1849/LUAR-CRUD) encoder and its custom Python code on first use. Review the [source](https://huggingface.co/rrivera1849/LUAR-CRUD/blob/8b36ce7f289ee91900a7dff0eaccf5cdca745ab1/model.py) before enabling it. Basic inversion skips this download.

LUAR compares each candidate's style to the **input paraphrase**. The smallest cosine similarity comes first. Ties preserve generation order, including repeated draws. This works without knowing the original, but greater stylistic distance can also change meaning. LUAR considers the first 512 tokens. The paper requested 100 draws. Eight costs less, and you can change `n` or skip ranking entirely. Use [the runnable example](examples/invert.py) to inspect all scores.

In our seeded example the first draw also ranked first (cosine 0.524). It added a criticism about how little the film had to say. The most similar candidate (0.963) read “The performances were great, although the story felt predictable.” Review the candidates before choosing one if details matter.

## Training and citation

[Train a paraphrase inverter](TRAINING.md) with your own JSONL pairs or a public RAID walkthrough. The implementation follows the checkpoint configuration [mistralai/Mistral-7B-v0.3](https://huggingface.co/mistralai/Mistral-7B-v0.3). The paper names the Instruct variant. The training guide describes the difference.

### Cite the paper

[ACL Anthology](https://aclanthology.org/2025.findings-acl.227/) · [arXiv](https://arxiv.org/abs/2410.21637) · [Hugging Face paper](https://huggingface.co/papers/2410.21637) · [CITATION.cff](CITATION.cff)

The preprint uses “Machine-Text Detectors” in the title. Please cite the published ACL version below.

```bibtex
@inproceedings{rivera-soto-etal-2025-mitigating,
  title = {Mitigating Paraphrase Attacks on Machine-Text Detection via Paraphrase Inversion},
  author = {Rivera Soto, Rafael Alberto and Chen, Barry Y. and Andrews, Nicholas},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  year = {2025},
  pages = {4421--4433},
  doi = {10.18653/v1/2025.findings-acl.227},
  url = {https://aclanthology.org/2025.findings-acl.227/}
}
```

## License

The code is provided under the [MIT License](LICENSE). Refer to the linked model and dataset cards for their own terms. The [original research scripts](https://github.com/rrivera1849/inversion/tree/4b614852a64283ebff32db988ea5d0eb7f17f215/src) remain in the project history.
