"""CPU integration without any Hub account or downloads."""

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast

from paraphrase_inversion import Inverter
from paraphrase_inversion.inverter import STOP, prompt


def test_local_model(tmp_path):
    torch.manual_seed(43)
    backend = Tokenizer(models.BPE(unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.train_from_iterator(
        [prompt("hello") + STOP],
        trainers.BpeTrainer(
            vocab_size=300,
            special_tokens=["<unk>", "<s>", "</s>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        ),
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )
    tok.save_pretrained(tmp_path)
    config = MistralConfig(
        vocab_size=len(tok),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
    )
    model = MistralForCausalLM(config).eval()
    model.save_pretrained(tmp_path)
    inv = Inverter.from_pretrained(tmp_path, device="cpu")
    ids = torch.tensor([[4, 5, 6, 7], [4, 5, 8, 9]])
    with torch.no_grad():
        logits = inv.model(ids).logits
    torch.testing.assert_close(logits[0, :2], logits[1, :2], rtol=0, atol=1e-6)
    assert inv.invert(["hello", "a different input"], max_new_tokens=2)[0] == inv.invert(
        "hello", max_new_tokens=2
    )
    assert inv.generate("hello", n=2, max_new_tokens=3, seed=1) == inv.generate(
        "hello", n=2, max_new_tokens=3, seed=1
    )
