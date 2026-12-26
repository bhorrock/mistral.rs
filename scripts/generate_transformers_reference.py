# /// script
# requires-python = ">=3.10"
# dependencies = ["torch==2.16.0", "transformers==5.27.1", "safetensors", "numpy"]
# ///
"""Write tiny random-weight models and their Transformers outputs for mistralrs-core/src/models/reference_tests.rs."""

import json
from pathlib import Path

import torch
import transformers
from safetensors.torch import save_file

OUTPUT_ROOT = (
    Path(__file__).resolve().parent.parent
    / "mistralrs-core/tests/fixtures/transformers"
)
SEED = 1276
NORM_NOISE = 0.1
PROMPT_LENGTHS = (12, 12, 12, 1, 5, 30)
NEW_TOKENS = 12
# At least twice the largest tolerance in reference_tests.rs, so allowed rounding cannot change a token.
MIN_TOP_MARGIN = 2e-2

LLAMA = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_act": "silu",
    "hidden_size": 24,
    "intermediate_size": 40,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 64,
    "rms_norm_eps": 1e-6,
    # Not 10000, so ignoring the configured value shows up.
    "rope_theta": 500.0,
    "max_position_embeddings": 128,
    "tie_word_embeddings": False,
}
CONFIGS = {
    # MiniCPM5 is a Llama whose heads are wider than hidden_size / num_attention_heads.
    "minicpm5": LLAMA | {"head_dim": 8},
    "llama3": LLAMA
    | {
        "tie_word_embeddings": True,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 32,
        },
    },
}


def build_model(config):
    config = transformers.AutoConfig.for_model(**config)
    config._attn_implementation = "eager"
    model = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    generator = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for name, weight in sorted(model.named_parameters()):
            noise = torch.randn(weight.shape, generator=generator)
            if "norm" in name:
                weight.copy_(1 + NORM_NOISE * noise)
            else:
                weight.copy_(noise / config.hidden_size**0.5)
    return model.eval()


def reference(model):
    generator = torch.Generator().manual_seed(SEED)
    vocab_size = model.config.vocab_size
    tensors = {}
    for index, length in enumerate(PROMPT_LENGTHS):
        prompt = torch.randint(vocab_size, (1, length), generator=generator)
        tokens = model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            max_new_tokens=NEW_TOKENS,
            eos_token_id=None,
            pad_token_id=0,
        )
        with torch.no_grad():
            logits = model(tokens).logits[0]
        best, second = logits[length - 1 : -1].topk(2).values.unbind(-1)
        margin = (best - second).min().item()
        if margin < MIN_TOP_MARGIN:
            raise SystemExit(f"prompt {index} has a near-tie ({margin}); change SEED")
        tensors[f"{index}.prompt"] = prompt[0]
        tensors[f"{index}.tokens"] = tokens[0]
        tensors[f"{index}.logits"] = logits
    return tensors


def main():
    # One key, because safetensors writes several in random order.
    generator = f"torch {torch.__version__}, transformers {transformers.__version__}"
    for name, config in CONFIGS.items():
        output = OUTPUT_ROOT / name
        output.mkdir(parents=True, exist_ok=True)
        model = build_model(config)
        (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        weights = {
            key: value.clone()
            for key, value in model.state_dict().items()
            if not (config["tie_word_embeddings"] and key == "lm_head.weight")
        }
        save_file(weights, output / "model.safetensors", metadata={"format": "pt"})
        save_file(
            {
                key: value.contiguous().clone()
                for key, value in reference(model).items()
            },
            output / "reference.safetensors",
            metadata={"generator": generator},
        )


if __name__ == "__main__":
    main()
