import json
import sys
from pathlib import Path

import pytest

import lm

CONF = Path(__file__).resolve().parents[2] / "data" / "hf_configs"


def test_qwen3_025b_shape_and_params():
    c = json.loads((CONF / "qwen3-0.25b.json").read_text())
    assert (c["model_type"], c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"],
            c["intermediate_size"], c["head_dim"], c["vocab_size"], c["tie_word_embeddings"]) == ("qwen3", 20, 640, 10, 5, 2048, 128, 151936, True)
    assert c["max_position_embeddings"] >= 512 + 32
    p = lm.param_counts(c)
    assert p["params"] / 1e6 == pytest.approx(225.1, abs=0.1) and p["linear_params"] / 1e6 == pytest.approx(225.0, abs=0.1)
