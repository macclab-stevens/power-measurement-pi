# tests/test_lm_hf.py -- R7 Task 11: offline HF language models, real KV-cache decode, int8-dynamic / bf16 LMs
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest

pytest.importorskip("transformers")
import torch

import run
import tasks
from tasks import TokenLMTask, make_task

TINY = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 300,
        "max_position_embeddings": 256, "rope_theta": 10000.0, "tie_word_embeddings": True}


def _opt(tmp_path, quant="fp32", seq=16, gen=4):
    (tmp_path / "tiny.json").write_text(json.dumps(TINY))
    return SimpleNamespace(seq=seq, gen=gen, quant=quant, hf_config_dir=str(tmp_path))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """hf-config must build from the local JSON: any from_pretrained is a failure."""
    import transformers

    def boom(*a, **k):
        raise AssertionError("from_pretrained called: this path must not touch the network")
    monkeypatch.setattr(transformers.PreTrainedModel, "from_pretrained", boom)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", boom)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", boom)


def test_builds_from_dict_config_and_prefills(tmp_path):
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path))
    assert sum(p.numel() for p in t.module.parameters()) > 0
    assert t.modes() == ["prefill", "decode"]
    out = t.run_one("prefill")
    assert out.logits.shape == (1, 16, 300)
    assert t.oracle()


def test_decode_cache_stays_at_seq(tmp_path):
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, seq=16))
    for _ in range(5):
        t.run_one("decode")
        assert t.cache_len() == 16          # cropped back after every token step
    # decode really uses the cache: one token in, logits for one position
    assert t.run_one("decode").logits.shape == (1, 1, 300)


def test_decode_matches_full_forward(tmp_path):
    """A cached one-token step equals the last position of a full forward over seq+1 tokens."""
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, seq=8))
    tok = t.next_token()
    out = t.run_one("decode")
    full = t.module(torch.cat([t.prompt_ids(), tok], dim=1)).logits[:, -1]
    assert torch.allclose(out.logits[:, -1], full, atol=1e-4)


def test_oracle_generates_gen_tokens(tmp_path):
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, seq=8, gen=5))
    assert t.generate().shape == (1, 5)
    assert t.oracle()


def test_int8_dynamic_quantizes_linears(tmp_path):
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, quant="int8-dynamic"))
    assert t.variant["quantized_modules"] > 0
    assert t.variant["quant"] == "int8-dynamic"
    assert t.oracle()


def test_bf16_runs(tmp_path):
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, quant="bf16"))
    assert next(t.module.parameters()).dtype == torch.bfloat16
    assert t.run_one("prefill").logits.dtype == torch.bfloat16
    assert t.run_one("decode").logits.dtype == torch.bfloat16
    assert t.oracle()


def test_unknown_config_and_bad_quant(tmp_path):
    with pytest.raises(ValueError, match="no HF config"):
        make_task("lm", "hf-config:nope", _opt(tmp_path))
    with pytest.raises(ValueError, match="--quant"):
        make_task("lm", "hf-config:tiny", _opt(tmp_path, quant="fp16"))


def test_repo_configs_exist_and_parse():
    d = os.path.join(os.path.dirname(__file__), "..", "data", "hf_configs")
    from transformers import AutoConfig
    for n in ("smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m"):
        cfg = json.load(open(os.path.join(d, n + ".json")))
        c = AutoConfig.for_model(cfg.pop("model_type"), **cfg)
        assert c.hidden_size > 0 and c.num_hidden_layers > 0


def test_minigpt_unchanged():
    t = make_task("lm", "minigpt", SimpleNamespace(seq=8, gen=4, quant="fp32"))
    assert t.run_one("decode").shape[1] == 1
    assert t.oracle()


def test_run_guard_allows_lm_int8_dynamic_and_bf16(capsys):
    for q in ("int8-dynamic", "bf16"):
        a = run.parse_args(["--task", "lm", "--model", "hf-config:smollm2-135m", "--quant", q, "--gen", "8"])
        assert a.gen == 8 and a.quant == q
    for task, q in (("lm", "fp16"), ("lm", "int8-static"), ("image", "bf16"), ("train", "bf16")):
        with pytest.raises(SystemExit):
            run.parse_args(["--task", task, "--quant", q, "--model", "x"])
    capsys.readouterr()


def test_timing_cli_can_time_an_lm_decode():
    import timing
    a = timing.build_parser().parse_args(["--model", "hf-config:x", "--imgsz", "1", "--out", "o", "--task", "lm",
                                          "--seq", "32", "--gen", "8", "--mode", "decode", "--quant", "bf16"])
    o = timing.make_opts(a.task, a.imgsz, a.batch, a.quant, None, seq=a.seq, gen=a.gen)
    assert (o.seq, o.gen, a.mode, o.quant) == (32, 8, "decode", "bf16")


# ---- fix round 1: sliding-window caches, reduced-depth repo configs ---------------------------------
GEMMA_TINY = {"model_type": "gemma3_text", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 3,
              "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16, "vocab_size": 300,
              "max_position_embeddings": 256, "sliding_window": 8, "sliding_window_pattern": 3,
              "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
              "query_pre_attn_scalar": 16, "tie_word_embeddings": True}


def _gemma(tmp_path, seq, quant="fp32"):
    (tmp_path / "gtiny.json").write_text(json.dumps(GEMMA_TINY))
    return make_task("lm", "hf-config:gtiny",
                     SimpleNamespace(seq=seq, gen=4, quant=quant, hf_config_dir=str(tmp_path)))


def _layer_state(t):
    return [(l.keys.shape[-2], l.get_seq_length()) for l in t._cache.layers]


@pytest.mark.parametrize("seq", [6, 20])    # below and beyond sliding_window=8
def test_sliding_window_decode_restores_every_layer(tmp_path, seq):
    t = _gemma(tmp_path, seq)
    t.run_one("decode")
    s0 = _layer_state(t)
    for _ in range(3):
        t.run_one("decode")
        assert _layer_state(t) == s0
    assert t.cache_len() == seq


@pytest.mark.parametrize("seq", [6, 20])
def test_sliding_window_decode_matches_full_forward(tmp_path, seq):
    t = _gemma(tmp_path, seq)
    for _ in range(2):
        tok = t.next_token()
        out = t.run_one("decode")
        full = t.module(torch.cat([t.prompt_ids(), tok], dim=1)).logits[:, -1]
        assert torch.allclose(out.logits[:, -1], full, atol=1e-4)


@pytest.mark.parametrize("name", ["smollm2-135m", "smollm2-360m", "qwen2.5-0.5b", "tinyllama-1.1b", "gemma-3-270m"])
def test_repo_configs_reduced_depth_decode(tmp_path, name):
    d = os.path.join(os.path.dirname(__file__), "..", "data", "hf_configs")
    cfg = json.load(open(os.path.join(d, name + ".json")))
    cfg["num_hidden_layers"] = 2
    if "layer_types" in cfg:
        cfg["layer_types"] = cfg["layer_types"][:2]
    (tmp_path / "red.json").write_text(json.dumps(cfg))
    t = make_task("lm", "hf-config:red", SimpleNamespace(seq=16, gen=2, quant="fp32", hf_config_dir=str(tmp_path)))
    assert t.run_one("prefill").logits.shape[1] == 16
    assert t.run_one("decode").logits.shape[1] == 1
    assert t.cache_len() == 16


# ---- R7 Phase 7 Task 1: generate_request ----------------------------------------------------------
def test_generate_request_returns_finite_times_and_leaves_the_measured_cache(tmp_path):
    import math
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, seq=16, gen=4))
    t.run_one("decode")
    cache, nxt = t._cache, t._next
    seen = []
    real = t.step
    t.step = lambda name: (seen.append(name), real(name))[1]
    pre, dec = t.generate_request(10, 3)
    assert math.isfinite(pre) and pre > 0 and math.isfinite(dec) and dec > 0
    assert seen == ["prefill", "decode"]
    assert t._cache is cache and t._next is nxt and t.cache_len() == 16


def test_generate_request_checks_the_cache_length(tmp_path, monkeypatch):
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, seq=16, gen=4))
    import transformers
    monkeypatch.setattr(transformers.DynamicCache, "get_seq_length", lambda self, *a, **k: 7)
    with pytest.raises(RuntimeError, match="cache length"):
        t.generate_request(8, 2)


def test_generate_request_refuses_minigpt_and_oversized_prompts(tmp_path):
    with pytest.raises(RuntimeError, match="HF"):
        make_task("lm", "minigpt", SimpleNamespace(seq=8, gen=2, quant="fp32")).generate_request(4, 2)
    t = make_task("lm", "hf-config:tiny", _opt(tmp_path, seq=16, gen=4))
    with pytest.raises(ValueError, match="prompt_tokens"):
        t.generate_request(17, 2)
