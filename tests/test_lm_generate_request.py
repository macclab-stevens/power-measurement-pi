# tests/test_lm_generate_request.py -- TokenLMTask.generate_request with a stand-in HF module (torch only), so it runs where
# `transformers` is absent (the NUC). The real-model versions are at the end of tests/test_lm_hf.py (they need transformers).
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pytest
import torch
import torch.nn as nn

from tasks import TokenLMTask


class FakeCache:
    def __init__(self):
        self.n = 0

    def get_seq_length(self):
        return self.n


class FakeHF(nn.Module):
    """Logits over a 50-token vocab; the cache grows by the number of fed tokens, like a DynamicCache."""
    config = SimpleNamespace(vocab_size=50, max_position_embeddings=64)

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(2, 50)
        self.calls = []

    def forward(self, ids, past_key_values=None, use_cache=False):
        self.calls.append((tuple(ids.shape), past_key_values is not None, use_cache))
        cache = past_key_values if past_key_values is not None else FakeCache()
        cache.n += ids.shape[1]
        return SimpleNamespace(logits=self.lin(torch.zeros(1, ids.shape[1], 2)), past_key_values=cache)


def _task(seq=16):
    t = TokenLMTask()
    t._hf, t._seq, t._module = True, seq, FakeHF()
    t._ids = torch.arange(seq, dtype=torch.int64)[None]
    t.step = lambda name: (t.seen.append(name), __import__("contextlib").nullcontext())[1]
    t.seen = []
    return t


def test_generate_request_prefills_p_then_decodes_n_single_tokens():
    t = _task()
    pre, dec = t.generate_request(10, 3)
    assert t._module.calls == [((1, 10), False, True)] + [((1, 1), True, True)] * 3
    assert t.seen == ["prefill", "decode"] and pre > 0 and dec > 0 and pre < float("inf")


def test_generate_request_leaves_the_measured_cache_alone():
    t = _task()
    sentinel, nxt = FakeCache(), torch.tensor([[7]])
    t._cache, t._next = sentinel, nxt
    t.generate_request(8, 2)
    assert t._cache is sentinel and sentinel.n == 0 and t._next is nxt


def test_generate_request_checks_the_cache_length(monkeypatch):
    t = _task()
    monkeypatch.setattr(FakeCache, "get_seq_length", lambda self: 7)
    with pytest.raises(RuntimeError, match="cache length 7 != prompt_tokens\\+new_tokens 12"):
        t.generate_request(8, 4)


def test_generate_request_rejects_minigpt_and_bad_sizes():
    with pytest.raises(RuntimeError, match="HF"):
        TokenLMTask().generate_request(4, 2)
    t = _task(seq=16)
    with pytest.raises(ValueError, match="prompt_tokens"):
        t.generate_request(17, 2)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        t.generate_request(16, 60)
