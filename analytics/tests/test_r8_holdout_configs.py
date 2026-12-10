import json
from pathlib import Path

import pytest

import lm

CONF = Path(__file__).resolve().parents[2] / "data" / "hf_configs"

EXPECTED = {
    "llama-250m": ("llama", 24, 896, 14, 7, 2304, 64, 49152, 250.5, 250.5),
    "qwen2-700m": ("qwen2", 28, 1152, 18, 3, 4608, 64, 151936, 707.8, 707.6),
    "qwen3-430m": ("qwen3", 24, 896, 14, 7, 2816, 128, 151936, 433.4, 433.4),
    "gemma3-550m": ("gemma3_text", 22, 896, 8, 2, 3584, 256, 262144, 547.8, 547.7),
}


@pytest.mark.parametrize("stem,spec", list(EXPECTED.items()))
def test_holdout2_lm_shapes_and_params(stem, spec):
    mt, L, H, nh, nkv, I, hd, V, params_m, linear_m = spec
    c = json.loads((CONF / f"{stem}.json").read_text())
    assert (
        c["model_type"],
        c["num_hidden_layers"],
        c["hidden_size"],
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["intermediate_size"],
        c.get("head_dim", c["hidden_size"] // c["num_attention_heads"]),
        c["vocab_size"],
        c["tie_word_embeddings"],
    ) == (mt, L, H, nh, nkv, I, hd, V, True)
    assert c["max_position_embeddings"] >= 256 + 96
    p = lm.param_counts(c)
    assert p["params"] / 1e6 == pytest.approx(params_m, abs=0.1)
    assert p["linear_params"] / 1e6 == pytest.approx(linear_m, abs=0.2)


def test_all_hf_config_shapes_are_unique():
    for stem in EXPECTED:
        assert (CONF / f"{stem}.json").is_file()
    seen = {}
    for p in sorted(CONF.glob("*.json")):
        c = json.loads(p.read_text())
        sig = (
            c["model_type"],
            c["num_hidden_layers"],
            c["hidden_size"],
            c["num_attention_heads"],
            c.get("num_key_value_heads"),
            c["intermediate_size"],
        )
        assert sig not in seen, f"{p.stem} duplicates {seen[sig]}: {sig}"
        seen[sig] = p.stem
