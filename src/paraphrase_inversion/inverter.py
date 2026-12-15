"""Shared prompt, checkpoint loading and generation. Heavy imports stay lazy."""

import json
from dataclasses import dataclass
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("models.json").read_text())
STOP = "\n#####\n"


def prompt(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty paraphrase")
    return (
        "[INST] The following passage is a mix of human and machine text, "
        f"recover the original human text: {text}[/INST]\n###Output: "
    )


def clean_output(decoded: str) -> str:
    """Remove the stop marker and collapse a whole-output paragraph loop."""
    text = decoded.partition(STOP)[0].strip()
    # Greedy decoding can repeat a single paragraph until the token budget
    # cuts off the last copy. Preserve two copies or any distinct continuation.
    parts = text.split("\n\n")
    if (
        len(parts) >= 3
        and all(p == parts[0] for p in parts[:-1])
        and parts[0].startswith(parts[-1])
        and (len(parts) > 3 or parts[-1] == parts[0])
    ):
        return parts[0]
    return text


def resolve(name):
    """Pin official models even when addressed by full Hub ID."""
    if Path(name).is_dir():
        return str(name), None
    for key, spec in {**MANIFEST["models"], "base": MANIFEST["base"]}.items():
        if str(name) in (key, spec["id"]):
            return spec["id"], spec["revision"]
    raise ValueError(
        f"Unknown model {name}. Choose {list(MANIFEST['models'])} or a local directory."
    )


def load_model(name, device=None, precision="auto"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_id, revision = resolve(name)
    adapter = Path(model_id) / "adapter_config.json"
    if adapter.is_file():
        config = json.loads(adapter.read_text())
        model_id = config["base_model_name_or_path"]
        revision = config.get("revision")
    dtype = {
        "auto": torch.float32 if str(device).startswith("cpu") else torch.float16,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[precision]
    tokenizer = AutoTokenizer.from_pretrained(
        name if adapter.is_file() else model_id,
        revision=None if adapter.is_file() else revision,
        padding_side="left",
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, dtype=dtype, use_safetensors=True
    ).to(device)
    if adapter.is_file():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(name))
    return model.eval(), tokenizer


@dataclass(frozen=True)
class RankedCandidate:
    text: str
    cosine_similarity: float


def order_candidates(candidates, embeddings):
    import torch.nn.functional as F

    scores = F.cosine_similarity(embeddings[:1], embeddings[1:]).tolist()
    pairs = [RankedCandidate(t, s) for t, s in zip(candidates, scores, strict=True)]
    return sorted(pairs, key=lambda pair: pair.cosine_similarity)


class Inverter:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self._ranker = None

    @classmethod
    def from_pretrained(cls, name=MANIFEST["default"], *, device=None, precision="auto"):
        """Load a named release checkpoint or local model/adapter directory."""
        return cls(*load_model(name, device, precision))

    def invert(self, text, **kwargs):
        """Return one reconstruction for a string, or a list for a batch."""
        single = isinstance(text, str)
        outputs = self._decode([text] if single else list(text), **kwargs)
        return outputs[0] if single else outputs

    def generate(self, text, n=8, temperature=0.7, top_p=0.9, seed=None, **kwargs):
        """Return ordered draws for one passage, including duplicates."""
        return self._decode([text], n=n, temperature=temperature, top_p=top_p, seed=seed, **kwargs)

    def _decode(
        self, texts, *, n=1, temperature=0.0, top_p=0.9, seed=None, batch_size=4, max_new_tokens=544
    ):
        import torch

        if min(n, batch_size, max_new_tokens) < 1 or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("Use positive sizes, temperature >= 0 and 0 < top_p <= 1")
        if n > 1 and not temperature:
            raise ValueError("Multiple draws require positive temperature")
        prompts = [prompt(t) for t in texts for _ in range(n)]
        opts = {"do_sample": temperature > 0}
        if temperature:
            opts.update(temperature=temperature, top_p=top_p)
        device = self.model.device
        devices = [device] if device.type == "cuda" else []
        outputs = []
        with (
            torch.inference_mode(),
            torch.random.fork_rng(devices=devices, enabled=seed is not None),
        ):
            if seed is not None:
                torch.random.default_generator.manual_seed(seed)
                if devices:
                    with torch.cuda.device(device):
                        torch.cuda.manual_seed(seed)
            for start in range(0, len(prompts), batch_size):
                inputs = self.tokenizer(
                    prompts[start : start + batch_size],
                    padding=True,
                    return_tensors="pt",
                    return_token_type_ids=False,
                ).to(device)
                width = inputs.input_ids.shape[1]
                if width + max_new_tokens > self.model.config.max_position_embeddings:
                    raise ValueError("Passage plus output budget exceeds model context")
                tokens = self.model.generate(
                    **inputs,
                    **opts,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    stop_strings=[STOP],
                    tokenizer=self.tokenizer,
                )
                decoded = self.tokenizer.batch_decode(tokens[:, width:], skip_special_tokens=True)
                outputs.extend(clean_output(t) for t in decoded)
        return outputs

    def rank(self, text, candidates, *, method="luar", batch_size=16):
        """Order by ascending stylistic similarity. Loads pinned LUAR code on demand."""
        if method != "luar" or not candidates or batch_size < 1:
            raise ValueError("Provide candidates, positive batch size and method='luar'")
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._ranker is None:
            spec = MANIFEST["ranker"]
            tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["revision"])
            encoder = AutoModel.from_pretrained(
                spec["id"], revision=spec["revision"], trust_remote_code=True, use_safetensors=True
            )
            self._ranker = (tok, encoder.to(self.model.device).eval())
        tok, encoder = self._ranker
        items = [text, *candidates]
        vectors = []
        with torch.inference_mode():
            for i in range(0, len(items), batch_size):
                batch = tok(
                    items[i : i + batch_size],
                    padding="max_length",
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                vectors.append(
                    encoder(
                        **{
                            k: batch[k][:, None, :].to(encoder.device)
                            for k in ("input_ids", "attention_mask")
                        }
                    )
                )
            return order_candidates(candidates, torch.cat(vectors))
