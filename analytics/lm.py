"""Language-model analytics (R7 Task 12): static descriptors of the `data/hf_configs` models, the per-configuration
table of measured LM cells, `LMModel` (a physics-structured predictor of prefill and decode time and power) and the
numbers the mission composer's `generate` phase needs.

What an LM cell measures (src/tasks.py TokenLMTask). Mode `prefill` is one forward over `seq` tokens, so a frame is `seq`
tokens; mode `decode` is ONE token step with the KV cache at context `seq` (restored after each step), so a frame is one
token at context `seq`. Per-mode latency is run_meta `latency_ms_per_mode[mode].mean`; energy and mean power per mode are
derive.py's (energy_mJ_per_image, mean_P_W: board power including the idle floor, as for image cells). The old-rig `minigpt`
cells have no per-mode latency (and no HF config), so `lm_table` leaves them out, counted in a warning.

Descriptors (`describe`), from the config JSON only (no torch):
  linear_params    layer projections (q, k, v, o, gate, up, down) plus the lm_head (V x H, computed even when tied);
  weight_bytes     bytes streamed per decoded token: linear_params at the quant's dtype (fp32 4, bf16 2, int8-dynamic 1) plus
                   the norm weights at fp32; the embedding table is excluded (a decode step gathers one row);
  resident_bytes   bytes in memory: every parameter at the dtype; for int8-dynamic the embedding and norms stay fp32
                   (nn.Linear is what quantize_dynamic converts; a tied lm_head becomes an int8 copy);
  kv_bytes_per_token = 2 x layers x kv_heads x head_dim x dtype bytes (the KV cache is bf16 for bf16, else fp32);
  kv_bytes(seq)    sum over layers of 2 x kv_heads x head_dim x dtype x min(seq, window): gemma3 sliding layers keep only the
                   window (layer_types, else sliding_window_pattern: every pattern-th layer is global);
  dense_macs_per_token = linear_params (one multiply-accumulate per weight per token);
  attn_term(seq)   the attention-score elements per prefill token = n_heads x sum over layers of the mean causal context
                   (windowed for sliding layers): the softmax / mask / score-matrix traffic that is not a weight MAC;
  macs_per_token(seq) = dense + the QK^T and AV MACs of a prefill token (2 x n_heads x head_dim x mean context per layer);
  decode_macs(seq) = dense + the same MACs for one token at context seq.

Model (all times ms per token, GHz = the pinned clock, one thread count per fit: the cells so far use 4):
  decode  = a x weight_bytes/GHz + b x kv_bytes(seq)/GHz + c
  prefill = d x macs_per_token(seq)/GHz + e x attn_term(seq)/GHz + f            (non-negative least squares, row weights as M4Physics)
  power per phase = ridge of mean_P_W on [v2f, v2f x log(weight_bytes / macs), is_int8]   (decode macs = decode_macs, prefill = macs_per_token)
  energy per token = time x power.
`LMModel.lomo` leaves each model out in turn. `band_` (+/- fraction of energy, used by the mission composer) starts as the 90th
percentile of the in-sample energy error (`band_source_` "in-sample", flagged by the composer); `calibrate_band` replaces it by
the lomo 90th percentile (source "lomo").
Open until real LM cells exist: one MAC coefficient d for every quant (M4Physics has one per precision) and no thread term (fit
requires one thread count); both are to be decided at fit time on data.
"""
import json
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import data
import mode_a_models as mam
import tables

CONFIG_DIR = Path(__file__).resolve().parent.parent / "data" / "hf_configs"
LM_QUANTS = ("fp32", "int8-dynamic", "bf16")        # run.py --quant for --task lm (and the generate phase's `quant`)
LINEAR_BYTES = {"fp32": 4.0, "bf16": 2.0, "int8-dynamic": 1.0}
KV_BYTES = {"fp32": 4.0, "bf16": 2.0, "int8-dynamic": 4.0}
HF_PREFIX = "hf-config:"
FLOOR = 1e-9

DESCRIPTOR_COLUMNS = ["model", "quant", "seq", "gen", "cpu_mhz", "threads", "params", "linear_params", "weight_bytes", "resident_bytes",
                      "layers", "hidden", "kv_heads", "head_dim", "kv_bytes_per_token", "kv_bytes", "dense_macs_per_token",
                      "macs_per_token", "decode_macs", "attn_term", "cpu_ghz", "v2f", "is_int8", "base_model"]
MEASURE_COLUMNS = ["n_cells", "prefill_ms_per_token", "prefill_mJ_per_token", "prefill_P_W",
                   "decode_ms_per_token", "decode_mJ_per_token", "decode_P_W"]
TABLE_COLUMNS = DESCRIPTOR_COLUMNS + MEASURE_COLUMNS
CONFIG_KEY = ["model", "quant", "seq", "gen", "cpu_mhz", "threads"]


# ------------------------------------------------------------------ descriptors

def bare_name(model: str) -> str:
    """`hf-config:smollm2-135m` -> `smollm2-135m` (a name without the prefix is returned as it is)."""
    return str(model).removeprefix(HF_PREFIX)


@lru_cache(maxsize=None)
def load_config(name: str) -> dict:
    """The HF config.json of data/hf_configs/<name>.json (plain JSON, no transformers)."""
    path = CONFIG_DIR / f"{bare_name(name)}.json"
    if not path.is_file():
        raise ValueError(f"no HF config {path} (a model is a file stem in data/hf_configs)")
    return json.loads(path.read_text())


def _window_per_layer(cfg: dict) -> list[float]:
    """Attention window of each layer (inf for a global layer): layer_types when the config has it, else gemma3's
    sliding_window_pattern; a config whose sliding_window is switched off (qwen2 use_sliding_window false) is all global."""
    n, w = int(cfg["num_hidden_layers"]), cfg.get("sliding_window")
    types = cfg.get("layer_types")
    if types:
        return [float(w) if t == "sliding_attention" and w else float("inf") for t in types]
    if w and str(cfg.get("model_type", "")).startswith("gemma3") and cfg.get("sliding_window_pattern"):
        pat = int(cfg["sliding_window_pattern"])
        return [float(w) if (i + 1) % pat else float("inf") for i in range(n)]
    return [float("inf")] * n


def _mean_ctx(window: float, seq: int) -> float:
    """Mean number of attended positions of the tokens 1..seq of a prefill, for a layer with this window."""
    if not np.isfinite(window) or window >= seq:
        return (seq + 1) / 2.0
    w = int(window)
    return (w * (w + 1) / 2.0 + (seq - w) * w) / seq


def _check_quant(quant: str) -> None:
    if quant not in LM_QUANTS:
        raise ValueError(f"LM quant must be one of {LM_QUANTS}, got {quant!r}")


def param_counts(cfg: dict) -> dict:
    """{params, linear_params, norm_params, embed_params}: parameters by role (attention and MLP projections, qwen2's qkv
    biases, norm weights incl. gemma3's four per layer and q/k norms)."""
    H, L, nh = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
    nkv = int(cfg.get("num_key_value_heads") or nh)
    hd = int(cfg.get("head_dim") or H // nh)
    I, V = int(cfg["intermediate_size"]), int(cfg["vocab_size"])
    mt = str(cfg.get("model_type", ""))
    attn = H * nh * hd + 2 * H * nkv * hd + nh * hd * H
    mlp = 3 * H * I
    bias = (nh * hd + 2 * nkv * hd) if mt == "qwen2" else 0
    norms = (4 * H + 2 * hd) if mt.startswith("gemma3") else 2 * H
    head = 0 if cfg.get("tie_word_embeddings") else V * H
    linear = L * (attn + mlp) + V * H                        # the lm_head multiplies even when its weight is the embedding
    norm_params = L * norms + H
    embed = V * H
    return {"params": embed + head + L * (attn + mlp + bias + norms) + H, "linear_params": linear,
            "norm_params": norm_params, "embed_params": embed, "layer_bias": L * bias}


@lru_cache(maxsize=None)
def _describe(name: str, quant: str, seq: int) -> tuple:
    _check_quant(quant)
    cfg = load_config(name)
    pc = param_counts(cfg)
    H, L, nh = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"]), int(cfg["num_attention_heads"])
    nkv = int(cfg.get("num_key_value_heads") or nh)
    hd = int(cfg.get("head_dim") or H // nh)
    lb, kb = LINEAR_BYTES[quant], KV_BYTES[quant]
    win = _window_per_layer(cfg)
    lin = pc["linear_params"]
    resident = (lin * 1.0 + (pc["embed_params"] + pc["norm_params"]) * 4.0 + pc["layer_bias"] * 4.0) if quant == "int8-dynamic" \
        else pc["params"] * lb
    kv_tok = 2 * L * nkv * hd * kb
    kv = 2 * nkv * hd * kb * sum(min(float(seq), w) for w in win)
    attn_ctx = sum(_mean_ctx(w, seq) for w in win)
    full_ctx = sum(min(float(seq), w) for w in win)
    dense = float(lin)
    d = {"params": float(pc["params"]), "linear_params": dense,
         "weight_bytes": dense * lb + pc["norm_params"] * 4.0, "resident_bytes": float(resident),
         "layers": L, "hidden": H, "kv_heads": nkv, "head_dim": hd, "kv_bytes_per_token": float(kv_tok), "kv_bytes": float(kv),
         "dense_macs_per_token": dense, "macs_per_token": dense + 2 * nh * hd * attn_ctx,
         "decode_macs": dense + 2 * nh * hd * full_ctx, "attn_term": nh * attn_ctx}
    return tuple(d.items())


def describe(model: str, quant: str, seq: int) -> dict:
    """Static descriptors of (model, quant, seq) from its config JSON (see the module docstring)."""
    return dict(_describe(bare_name(model), quant, int(seq)))


def table_row(model: str, quant: str, seq: int, gen: int, cpu_mhz, threads) -> dict:
    """Descriptor columns (DESCRIPTOR_COLUMNS) of one LM configuration, no measurements."""
    name = bare_name(model)
    ghz = float(cpu_mhz) / 1000.0
    return {"model": name, "quant": quant, "seq": int(seq), "gen": int(gen), "cpu_mhz": int(cpu_mhz), "threads": int(threads),
            **describe(name, quant, seq), "cpu_ghz": ghz, "v2f": float(tables.vcore_v(float(cpu_mhz)) ** 2 * ghz),
            "is_int8": int(quant == "int8-dynamic"), "base_model": name}


# ------------------------------------------------------------------ the table of measured cells

def lm_table(cat: pd.DataFrame, derived: pd.DataFrame) -> pd.DataFrame:
    """One row per LM configuration (model, quant, seq, gen, cpu_mhz, threads) from the `lm` cells of `cat` (holdout
    sources excluded), averaging repeats: per-token prefill / decode latency (run_meta latency_ms_per_mode mean; prefill / seq),
    energy (derived energy_mJ_per_image; prefill / seq) and mean power per phase, plus the descriptors. Cells without
    `latency_ms_per_mode` (the old-rig minigpt cells), with a model that has no config in data/hf_configs, or without both
    modes in `derived` are left out, counted in a UserWarning. Columns: TABLE_COLUMNS (empty frame when nothing is left)."""
    cells = data.training_cells(cat)
    cells = cells[cells["task"] == "lm"]
    der = derived.set_index(["cell_id", "mode"]) if len(derived) else derived
    rows, skipped = [], {"no latency_ms_per_mode": 0, "no HF config": 0, "mode missing or empty": 0}
    for c in cells.itertuples():
        meta = data.read_meta(c.path)
        lat = meta.get("latency_ms_per_mode") or {}
        if not all((lat.get(m) or {}).get("mean") for m in ("prefill", "decode")):
            skipped["no latency_ms_per_mode"] += 1
            continue
        name = bare_name(meta.get("model", ""))
        if not str(meta.get("model", "")).startswith(HF_PREFIX) or not (CONFIG_DIR / f"{name}.json").is_file():
            skipped["no HF config"] += 1
            continue
        try:
            pre, dec = der.loc[(c.cell_id, "prefill")], der.loc[(c.cell_id, "decode")]
            if isinstance(pre, pd.DataFrame) or isinstance(dec, pd.DataFrame):
                raise ValueError(f"lm_table: duplicate (cell_id, mode) rows in `derived` for cell {c.cell_id}")
        except KeyError:
            skipped["mode missing or empty"] += 1
            continue
        seq = int(meta["seq_len"])
        vals = [pre["energy_mJ_per_image"], dec["energy_mJ_per_image"], pre["mean_P_W"], dec["mean_P_W"]]
        if not np.all(np.isfinite(vals)):
            skipped["mode missing or empty"] += 1
            continue
        rows.append({**table_row(name, c.quant, seq, meta.get("gen_tokens") or 0, c.cpu_mhz, c.threads),
                     "prefill_ms_per_token": float(lat["prefill"]["mean"]) / seq,
                     "prefill_mJ_per_token": float(pre["energy_mJ_per_image"]) / seq, "prefill_P_W": float(pre["mean_P_W"]),
                     "decode_ms_per_token": float(lat["decode"]["mean"]),
                     "decode_mJ_per_token": float(dec["energy_mJ_per_image"]), "decode_P_W": float(dec["mean_P_W"])})
    if sum(skipped.values()):
        why = ", ".join(f"{n} {k}" for k, n in skipped.items() if n)
        warnings.warn(f"lm_table: {sum(skipped.values())} LM cell(s) left out ({why}); the old-rig minigpt cells have no "
                      "latency_ms_per_mode", UserWarning, stacklevel=2)
    if not rows:
        return pd.DataFrame(columns=TABLE_COLUMNS)
    df = pd.DataFrame(rows)
    meas = ["prefill_ms_per_token", "prefill_mJ_per_token", "prefill_P_W", "decode_ms_per_token", "decode_mJ_per_token", "decode_P_W"]
    g = df.groupby(CONFIG_KEY, sort=True, as_index=False)
    out = g.agg({**{c: "first" for c in DESCRIPTOR_COLUMNS if c not in CONFIG_KEY}, **{c: "mean" for c in meas}})
    out["n_cells"] = g.size()["size"].to_numpy()
    return out[TABLE_COLUMNS].reset_index(drop=True)


# ------------------------------------------------------------------ the model

class LMModel:
    """Physics-structured LM predictor (module docstring). `fit(table, params)` takes an `lm_table`-shaped frame (measured
    columns of both phases) and `params` {"alpha": ridge penalty, default 1}; `predict(model, quant, seq, cpu_mhz, threads)`
    returns per-token time (ms), power (W) and energy (mJ) of both phases at KV context `seq`."""
    LAT_DECODE = ("a", "b", "c")
    LAT_PREFILL = ("d", "e", "f")
    POWER_TARGETS = {"decode": ("decode_P_W", "decode_macs"), "prefill": ("prefill_P_W", "macs_per_token")}

    @staticmethod
    def decode_design(df) -> np.ndarray:
        u = 1.0 / df["cpu_ghz"].to_numpy(float)
        return np.column_stack([df["weight_bytes"].to_numpy(float) * u, df["kv_bytes"].to_numpy(float) * u, np.ones(len(df))])

    @staticmethod
    def prefill_design(df) -> np.ndarray:
        u = 1.0 / df["cpu_ghz"].to_numpy(float)
        return np.column_stack([df["macs_per_token"].to_numpy(float) * u, df["attn_term"].to_numpy(float) * u, np.ones(len(df))])

    @staticmethod
    def power_design(df, macs_col: str) -> np.ndarray:
        v2f = df["v2f"].to_numpy(float)
        return np.column_stack([v2f, v2f * np.log(df["weight_bytes"].to_numpy(float) / df[macs_col].to_numpy(float)),
                                df["is_int8"].to_numpy(float)])

    @staticmethod
    def _positive(train, col):
        y = train[col].to_numpy(float)
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            raise ValueError(f"{col} must be finite and positive on the training set")
        return y

    def _nnls(self, train, col, design):
        y = self._positive(train, col)
        w = mam._row_weights(train, y)
        A = design(train) * w[:, None]
        scale = np.maximum(np.linalg.norm(A, axis=0), FLOOR)       # positive column scaling keeps the constraint set
        coef, _ = nnls(A / scale, y * w)
        return coef / scale

    def fit(self, train: pd.DataFrame, params: dict | None = None):
        params = params or {}
        if len(train) == 0:
            raise ValueError("LMModel.fit needs a non-empty training table")
        threads = sorted(set(int(t) for t in train["threads"]))
        if len(threads) != 1:
            raise ValueError(f"LMModel.fit: the training cells must share one threads value, got {threads} (no thread-scaling term yet)")
        train = train.copy()
        if "base_model" not in train.columns:
            train["base_model"] = train["model"]
        self.threads_ = threads[0]
        self.alpha_ = float(params.get("alpha", 1.0))
        self.decode_coef_ = self._nnls(train, "decode_ms_per_token", self.decode_design)
        self.prefill_coef_ = self._nnls(train, "prefill_ms_per_token", self.prefill_design)
        self.power_ = {}
        for ph, (col, macs) in self.POWER_TARGETS.items():
            y = self._positive(train, col)
            sw = mam._row_weights(train, y) ** 2
            sw = sw / sw.mean()
            pipe = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=self.alpha_))])
            pipe.fit(self.power_design(train, macs), y, ridge__sample_weight=sw)
            self.power_[ph] = pipe
        self._fitted = True
        self.seen_ = {(str(m), str(q)) for m, q in zip(train["model"], train["quant"])}
        pred = self.predict_table(train)
        err = np.abs(np.log(np.concatenate([pred["decode_mJ_per_token"], pred["prefill_mJ_per_token"]]) /
                            np.concatenate([train["decode_mJ_per_token"], train["prefill_mJ_per_token"]])))
        self.set_band(float(np.expm1(np.quantile(err, 0.9))), "in-sample")   # optimistic: calibrate_band replaces it
        return self

    BAND_SOURCES = ("in-sample", "lomo")

    def set_band(self, value: float, source: str):
        """The +/- fraction of the energy the mission composer quotes, and where it comes from: `in-sample` (90th percentile
        of the training error, not validated) or `lomo` (validated leave-one-model-out)."""
        if source not in self.BAND_SOURCES:
            raise ValueError(f"band source must be one of {self.BAND_SOURCES}, got {source!r}")
        self.band_, self.band_source_ = float(value), source
        return self

    def calibrate_band(self, table: pd.DataFrame, params: dict | None = None):
        """Replace the in-sample band by the 90th percentile of the leave-one-model-out energy error of `table` (both phases)."""
        r = self.lomo(table, params)
        ape = np.concatenate([r["ape_prefill_mJ"].to_numpy(float), r["ape_decode_mJ"].to_numpy(float)])
        return self.set_band(float(np.quantile(ape, 0.9)), "lomo")

    def coefficients(self) -> dict:
        mam._need_fit(self)
        return {**dict(zip(self.LAT_DECODE, self.decode_coef_)), **dict(zip(self.LAT_PREFILL, self.prefill_coef_))}

    def predict_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-token predictions for the descriptor rows of `df` (columns: the six measured ones, same names)."""
        mam._need_fit(self)
        out = pd.DataFrame(index=df.index)
        out["decode_ms_per_token"] = np.maximum(self.decode_design(df) @ self.decode_coef_, FLOOR)
        out["prefill_ms_per_token"] = np.maximum(self.prefill_design(df) @ self.prefill_coef_, FLOOR)
        for ph, (col, macs) in self.POWER_TARGETS.items():
            out[col] = np.maximum(self.power_[ph].predict(self.power_design(df, macs)), FLOOR)
            out[f"{ph}_mJ_per_token"] = out[f"{ph}_ms_per_token"] * out[col]     # ms x W = mJ
        return out

    def predict(self, model: str, quant: str, seq: int, cpu_mhz, threads: int | None = None) -> dict:
        """The six per-token numbers (prefill_/decode_ x ms_per_token, P_W, mJ_per_token) for one configuration."""
        mam._need_fit(self)
        threads = self.threads_ if threads is None else int(threads)
        if threads != self.threads_:
            raise ValueError(f"LMModel was fitted at {self.threads_} threads, asked for {threads}")
        row = pd.DataFrame([table_row(model, quant, seq, 0, cpu_mhz, threads)])
        return {k: float(v.iloc[0]) for k, v in self.predict_table(row).items()} | {"seq": int(seq)}

    @classmethod
    def lomo(cls, table: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        """Leave-one-model-out: fit on the other models, predict the held-out one. One row per held-out configuration with
        `ape_<target>` (absolute percentage error, fraction) for prefill / decode ms, power and energy."""
        models = sorted(set(table["model"]))
        if len(models) < 2:
            raise ValueError("lomo needs at least two models")
        outs = []
        for m in models:
            test = table[table["model"] == m]
            p = cls().fit(table[table["model"] != m], params).predict_table(test)
            o = test[CONFIG_KEY].copy()
            for ph in ("prefill", "decode"):
                for short, col in (("ms", f"{ph}_ms_per_token"), ("P", f"{ph}_P_W"), ("mJ", f"{ph}_mJ_per_token")):
                    o[f"ape_{ph}_{short}"] = (p[col] / test[col] - 1.0).abs()
            outs.append(o)
        return pd.concat(outs, ignore_index=True)


def decode_context(prompt_tokens: int, new_tokens: int) -> int:
    """KV context at which one decode step stands in for all `new_tokens` of a generation: the mean over the steps
    (prompt_tokens, ..., prompt_tokens + new_tokens - 1), rounded (exact for the linear terms of a full-attention model)."""
    return int(round(prompt_tokens + (new_tokens - 1) / 2.0))
