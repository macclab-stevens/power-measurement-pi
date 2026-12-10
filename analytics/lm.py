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
import dataclasses
import datetime as dt
import hashlib
import json
import math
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
import settings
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
R7_LM_JSON = settings.HERE / "reports" / "r7" / "lm_model.json"     # the R7 quote-path LM (Task 4); read at call time
GATED_QUANTS = ["fp32", "int8-dynamic"]                              # protocol P4: bf16 is exploratory, in no fit
R7_LM_SCHEMA = "r7-lm-1"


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

MEASURES = ["prefill_ms_per_token", "prefill_mJ_per_token", "prefill_P_W", "decode_ms_per_token", "decode_mJ_per_token", "decode_P_W"]
CELL_COLUMNS = ["cell_id", "repeat"] + DESCRIPTOR_COLUMNS + MEASURES


def lm_cell_table(cat: pd.DataFrame, derived: pd.DataFrame, sources=None) -> pd.DataFrame:
    """One row per LM cell of `cat` (holdout sources excluded by `data.training_cells`): the rows `lm_table` averages, before
    averaging. `sources` (a tuple of catalogue sources, R7 Phase 7 B4): None keeps that selection; given, the cells of exactly those
    sources are read instead (holdout sources included: `lmhold.score` passes `("lmhold",)`), with the same LM-task filter and the same
    per-mode rules, so a holdout read is explicit and never reaches a training caller. Columns CELL_COLUMNS: cell_id, repeat, the descriptors and the six per-token measurements (run_meta
    latency_ms_per_mode mean, prefill / seq; derived energy_mJ_per_image, prefill / seq; mean power per phase). Cells without
    `latency_ms_per_mode` (the old-rig minigpt cells), with a model that has no config in data/hf_configs, or without both modes
    in `derived` are left out, counted in a UserWarning. R7 callers pass the P0 record, QC-primary cells only (Ruling 53:
    this function filters on source and task alone, so it sees every v7 LM cell it is given)."""
    if sources is None:
        cells = data.training_cells(cat)
    else:
        if isinstance(sources, str) or not len(tuple(sources)):
            raise ValueError(f"lm_cell_table: sources must be a non-empty tuple of catalogue sources, got {sources!r}")
        cells = cat[cat["source"].isin(tuple(sources))].reset_index(drop=True)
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
        rows.append({"cell_id": c.cell_id, "repeat": int(c.repeat) if pd.notna(c.repeat) else 0,
                     **table_row(name, c.quant, seq, meta.get("gen_tokens") or 0, c.cpu_mhz, c.threads),
                     "prefill_ms_per_token": float(lat["prefill"]["mean"]) / seq,
                     "prefill_mJ_per_token": float(pre["energy_mJ_per_image"]) / seq, "prefill_P_W": float(pre["mean_P_W"]),
                     "decode_ms_per_token": float(lat["decode"]["mean"]),
                     "decode_mJ_per_token": float(dec["energy_mJ_per_image"]), "decode_P_W": float(dec["mean_P_W"])})
    if sum(skipped.values()):
        why = ", ".join(f"{n} {k}" for k, n in skipped.items() if n)
        warnings.warn(f"lm_table: {sum(skipped.values())} LM cell(s) left out ({why}); the old-rig minigpt cells have no "
                      "latency_ms_per_mode", UserWarning, stacklevel=2)
    return pd.DataFrame(rows, columns=CELL_COLUMNS) if rows else pd.DataFrame(columns=CELL_COLUMNS)


def lm_table(cat: pd.DataFrame, derived: pd.DataFrame) -> pd.DataFrame:
    """One row per LM configuration (model, quant, seq, gen, cpu_mhz, threads): `lm_cell_table` averaged over repeats
    (n_cells counts them), plus the descriptors. Columns: TABLE_COLUMNS (empty frame when nothing is left)."""
    df = lm_cell_table(cat, derived)
    if not len(df):
        return pd.DataFrame(columns=TABLE_COLUMNS)
    return _aggregate(df)


def _aggregate(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(CONFIG_KEY, sort=True, as_index=False)
    out = g.agg({**{c: "first" for c in DESCRIPTOR_COLUMNS if c not in CONFIG_KEY}, **{c: "mean" for c in MEASURES}})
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

    def _lat_design(self, design):
        """`design` as is (L0), or with one coefficient block per quant: every column times the row's quant indicator (L1).
        Read with getattr so an object pickled before L1 existed predicts as L0."""
        if not getattr(self, "per_quant_", False):
            return design
        quants = self.quants_

        def blocked(df):
            q = df["quant"].to_numpy().astype(str)
            unknown = sorted(set(q) - set(quants))
            if unknown:
                raise ValueError(f"LMModel (per-quant) was fitted on quants {quants}, asked for {unknown}")
            return np.hstack([design(df) * (q == k)[:, None] for k in quants])
        return blocked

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
        self.per_quant_ = bool(params.get("per_quant", False))       # L1 (R7 P4): separate latency coefficients per quant
        self.quants_ = sorted(set(str(q) for q in train["quant"]))
        self.decode_coef_ = self._nnls(train, "decode_ms_per_token", self._lat_design(self.decode_design))
        self.prefill_coef_ = self._nnls(train, "prefill_ms_per_token", self._lat_design(self.prefill_design))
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
        if not getattr(self, "per_quant_", False):
            return {**dict(zip(self.LAT_DECODE, self.decode_coef_)), **dict(zip(self.LAT_PREFILL, self.prefill_coef_))}
        names = lambda keys: [f"{k}[{q}]" for q in self.quants_ for k in keys]      # noqa: E731
        return {**dict(zip(names(self.LAT_DECODE), self.decode_coef_)), **dict(zip(names(self.LAT_PREFILL), self.prefill_coef_))}

    def state(self) -> dict:
        """The fitted model as plain JSON numbers (Ruling 77: `lm_model.json` pins the fit, not only the table it was fitted on):
        threads, alpha, per_quant, quants, both latency coefficient vectors, the seen (model, quant) pairs and, per phase, the power
        pipeline's scaler (mean, scale, var, n_samples_seen) and ridge (coef, intercept). Python floats round-trip exactly through
        JSON, so `from_state(json.loads(json.dumps(m.state())))` predicts bit-identically. The band is not part of it."""
        mam._need_fit(self)
        f = lambda a: [float(x) for x in np.asarray(a, float).ravel()]                    # noqa: E731
        power = {}
        for ph, pipe in self.power_.items():
            sc, rg = pipe.named_steps["scale"], pipe.named_steps["ridge"]
            power[ph] = {"mean": f(sc.mean_), "scale": f(sc.scale_), "var": f(sc.var_), "n_samples_seen": int(sc.n_samples_seen_),
                         "coef": f(rg.coef_), "intercept": float(rg.intercept_)}
        return {"threads": int(self.threads_), "alpha": float(self.alpha_), "per_quant": bool(getattr(self, "per_quant_", False)),
                "quants": list(self.quants_), "decode_coef": f(self.decode_coef_), "prefill_coef": f(self.prefill_coef_),
                "seen": sorted([m, q] for m, q in self.seen_), "power": power}

    @classmethod
    def from_state(cls, st: dict) -> "LMModel":
        """A fitted model built from `state()`'s numbers: nothing is refitted. Raises ValueError naming a missing key."""
        need = ("threads", "alpha", "per_quant", "quants", "decode_coef", "prefill_coef", "seen", "power")
        miss = [k for k in need if k not in st]
        if miss or sorted(st["power"]) != sorted(cls.POWER_TARGETS):
            raise ValueError(f"LMModel.from_state: coefficients lack {miss or 'a power phase'} (need {list(need)}, power phases "
                             f"{sorted(cls.POWER_TARGETS)})")
        m = cls()
        m.threads_, m.alpha_, m.per_quant_ = int(st["threads"]), float(st["alpha"]), bool(st["per_quant"])
        m.quants_ = [str(q) for q in st["quants"]]
        m.decode_coef_, m.prefill_coef_ = np.array(st["decode_coef"], float), np.array(st["prefill_coef"], float)
        m.power_ = {}
        for ph, p in st["power"].items():
            sc = StandardScaler()
            sc.mean_, sc.scale_, sc.var_ = (np.array(p[k], float) for k in ("mean", "scale", "var"))
            sc.n_samples_seen_, sc.n_features_in_ = int(p["n_samples_seen"]), len(p["mean"])
            rg = Ridge(alpha=m.alpha_)
            rg.coef_, rg.intercept_, rg.n_features_in_ = np.array(p["coef"], float), float(p["intercept"]), len(p["coef"])
            m.power_[ph] = Pipeline([("scale", sc), ("ridge", rg)])
        m.seen_ = {(str(a), str(b)) for a, b in st["seen"]}
        m._fitted = True
        m.set_band(0.0, "in-sample")                       # placeholder: the caller sets the validated band
        return m

    def predict_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-token predictions for the descriptor rows of `df` (columns: the six measured ones, same names)."""
        mam._need_fit(self)
        out = pd.DataFrame(index=df.index)
        out["decode_ms_per_token"] = np.maximum(self._lat_design(self.decode_design)(df) @ self.decode_coef_, FLOOR)
        out["prefill_ms_per_token"] = np.maximum(self._lat_design(self.prefill_design)(df) @ self.prefill_coef_, FLOOR)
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
        `ape_<target>` (absolute percentage error, fraction) for prefill / decode ms, power and energy, and `pred_<target>` with
        the held-out fold's prediction itself (pred_{prefill,decode}_{ms_per_token,P_W,mJ_per_token}), so ape = |pred / y - 1|."""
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
            for ph in ("prefill", "decode"):
                for col in (f"{ph}_ms_per_token", f"{ph}_P_W", f"{ph}_mJ_per_token"):
                    o[f"pred_{col}"] = p[col].to_numpy()
            outs.append(o)
        return pd.concat(outs, ignore_index=True)


def decode_context(prompt_tokens: int, new_tokens: int) -> int:
    """KV context at which one decode step stands in for all `new_tokens` of a generation: the mean over the steps
    (prompt_tokens, ..., prompt_tokens + new_tokens - 1), rounded (exact for the linear terms of a full-attention model)."""
    return int(round(prompt_tokens + (new_tokens - 1) / 2.0))


# ------------------------------------------------------------------ the R7 quote-path model (protocol P4)

def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _gated_rows(table_path: Path) -> pd.DataFrame:
    t = pd.read_csv(table_path)
    return t[t["quant"].isin(GATED_QUANTS)].reset_index(drop=True)


def write_lm_model(table_path, variant: str, params: dict, band: float, phase4: dict, protocol_commit: str, out=None) -> Path:
    """Write `lm_model.json` (schema r7-lm-1): the picked variant, its params, the leave-one-LM-out band, the sha256 of the
    committed `lm_table.csv` it is fitted on, the Phase 4 statuses, `calibrated_ok` (P4-c met) and `coefficients` (Ruling 77: the
    fitted model's own numbers, `LMModel.state()`, fitted here on the gated rows of the table). `protocol_commit` is a
    parameter because r7 imports this module. `out=None` resolves to `R7_LM_JSON` when called, so a monkeypatched path holds."""
    out = Path(R7_LM_JSON if out is None else out)
    table_path = Path(table_path)
    doc = {"schema": R7_LM_SCHEMA, "variant": variant, "params": dict(params), "band": float(band), "band_source": "lomo",
           "threads": 4, "gated_quants": list(GATED_QUANTS), "lm_table": table_path.name,
           "lm_table_sha256": _file_sha256(table_path), "phase4": dict(phase4),
           "calibrated_ok": phase4.get("P4-c") == "met", "protocol_commit": protocol_commit,
           "coefficients": LMModel().fit(_gated_rows(table_path), params).state()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2) + "\n")
    return out


REFIT_RTOL, REFIT_ATOL = 1e-6, 1e-12                 # the check's tolerance: a refit on another BLAS may differ in the last digits only
R7_LM_KEYS = ("schema", "variant", "params", "band", "band_source", "gated_quants", "lm_table", "lm_table_sha256", "calibrated_ok",
              "coefficients")


def _state_diff(a: dict, b: dict, path: str = "") -> str | None:
    """The first key path where two `LMModel.state()` dicts differ beyond REFIT_RTOL / REFIT_ATOL (numbers) or at all (the rest)."""
    if isinstance(a, dict):
        if not isinstance(b, dict) or sorted(a) != sorted(b):
            return path or "/"
        return next((d for k in sorted(a) if (d := _state_diff(a[k], b[k], f"{path}/{k}"))), None)
    if isinstance(a, list) and a and isinstance(a[0], (int, float)):
        ok = len(a) == len(b) and np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=REFIT_RTOL, atol=REFIT_ATOL)
        return None if ok else path
    if isinstance(a, float) and isinstance(b, float):
        return None if np.isclose(a, b, rtol=REFIT_RTOL, atol=REFIT_ATOL) else path
    return None if a == b else path


def load_r7_lm(path=None) -> "LMModel | None":
    """The R7 LM: None when the JSON is missing, else the model built from the stored `coefficients` (Ruling 77), with the lomo
    band and the JSON as `model.r7_meta_`. Raises ValueError for an unknown schema or a missing key (`calibrated_ok`, `gated_quants`
    and `coefficients` never default), for a changed `lm_table.csv` (sha256), and when a refit of the picked variant on the gated rows
    of `lm_table.csv` differs from the stored numbers beyond REFIT_RTOL (the check that the code still reproduces the fit). The
    stored numbers are the model; the refit only checks. `path=None` resolves to `R7_LM_JSON` when called."""
    path = Path(R7_LM_JSON if path is None else path)
    if not path.is_file():
        return None
    meta = json.loads(path.read_text())
    if meta.get("schema") != R7_LM_SCHEMA:
        raise ValueError(f"{path}: schema {meta.get('schema')!r} is not {R7_LM_SCHEMA!r}")
    miss = [k for k in R7_LM_KEYS if k not in meta]
    if miss:
        raise ValueError(f"{path}: missing {', '.join(miss)} (schema {R7_LM_SCHEMA} requires {', '.join(R7_LM_KEYS)})")
    table = path.parent / meta["lm_table"]
    if not table.is_file():
        raise ValueError(f"{path}: lm_table {table} is missing")
    got = _file_sha256(table)
    if got != meta["lm_table_sha256"]:
        raise ValueError(f"{table}: sha256 {got} differs from the {meta['lm_table_sha256']} that {path.name} was written for")
    model = LMModel.from_state(meta["coefficients"])
    bad = _state_diff(meta["coefficients"], LMModel().fit(_gated_rows(table), meta["params"]).state())
    if bad:
        raise ValueError(f"{path}: a refit from {table.name} differs from the stored coefficients at {bad} "
                         f"(rtol {REFIT_RTOL}): the fitting code or the table changed")
    model.set_band(meta["band"], meta["band_source"])
    model.r7_meta_ = meta
    return model


# ------------------------------------------------------------------ LM timing records (src/timing.py --task lm)

def rate_usable(ms_per_token) -> bool:
    """The one definition of "has a rate": a per-token latency that is not None and > 0 (a 0.0 ms record has no usable rate).
    `LMTiming.complete` and `tiers.with_lm_rates` share it."""
    return ms_per_token is not None and ms_per_token > 0


@dataclasses.dataclass(frozen=True)
class LMTiming:
    """Measured per-token latency of one LM configuration at one clock, from `r7-timing-1` files: prefill (mean / seq) and
    decode (mean) in ms per token; a mode without a usable file is None. `sources` are the files used, `started_utc` the latest."""
    model: str
    seq: int
    quant: str
    clock_mhz: int
    prefill_ms_per_token: float | None
    decode_ms_per_token: float | None
    sources: tuple
    started_utc: str
    calibrated: bool = False                       # every mode present was mapped through an LM timing calibration (Task 8)
    calibration_sha256: str | None = None          # sha256 of that calibration file

    @property
    def complete(self) -> bool:
        """Both phases timed: the only case in which a calibrated `generate` phase may use the record."""
        return rate_usable(self.prefill_ms_per_token) and rate_usable(self.decode_ms_per_token)


def parse_utc(text: str) -> dt.datetime:
    """An ISO timestamp as an aware datetime (a naive one is read as UTC)."""
    t = dt.datetime.fromisoformat(str(text))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


_utc = parse_utc


LM_CAL_SCHEMA = "r7-lm-timing-cal-1"
LM_TIMING_CALIBRATION = settings.HERE / "reports" / "r7" / "p7" / "lm_timing_calibration.json"
LM_CAL_MODES = ("prefill", "decode")


def load_lm_timing_calibration(path=None) -> dict:
    """{"modes": {mode: {scale, offset_ms, rel, n} or None}, "sha256", "path"} of an `lm-calibrated-check` file (default
    `LM_TIMING_CALIBRATION`). The affine map takes a timing FRAME time (ms) to the trace's frame latency; a mode with fewer than
    10 configurations is None (no calibration for it). LockboxError for a missing or foreign file, a non-finite or non-positive
    scale, a non-finite offset or a `rel` outside [0, 1)."""
    import lockbox
    p = Path(LM_TIMING_CALIBRATION if path is None else path)
    try:
        raw = p.read_bytes()
        d = json.loads(raw)
        if not isinstance(d, dict) or d.get("schema") != LM_CAL_SCHEMA:
            raise ValueError(f"schema is not {LM_CAL_SCHEMA}")
        modes = {}
        for m in LM_CAL_MODES:
            v = (d.get("modes") or {}).get(m)
            if v is None:
                modes[m] = None
                continue
            scale, off, rel = float(v["scale"]), float(v["offset_ms"]), float(v["rel"])
            if not (math.isfinite(scale) and scale > 0 and math.isfinite(off) and math.isfinite(rel) and 0 <= rel < 1):
                raise ValueError(f"{m}: need a finite scale > 0, a finite offset_ms and rel in [0, 1), got {scale}, {off}, {rel}")
            modes[m] = {"scale": scale, "offset_ms": off, "rel": rel, "n": int(v.get("n", 0))}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise lockbox.LockboxError(f"LM timing calibration {p} is unreadable or invalid: {exc}") from None
    return {"modes": modes, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(p)}


def load_lm_timing(paths, notes: list | None = None, calibration: dict | None = None) -> dict:
    """{(model, seq, quant, clock_mhz): LMTiming} from LM `r7-timing-1` files (a path, a directory of *.json or a list). The
    latest `started_utc` wins per key and mode; prefill and decode of a key are paired. A missing path raises LockboxError (as
    `--timing` does). Skipped with a line in `notes`: unreadable files, other schemas and image tasks, refused runs, threads
    != 4 or batch != 1, a quant outside GATED_QUANTS, an unknown mode, a non-positive latency. `calibration` (a
    `load_lm_timing_calibration` dict): each mode's frame time goes through its affine map (scale x frame + offset_ms) before the
    per-token division (prefill: calibrated frame / seq); a mode whose calibration is None stays raw. A record is `calibrated`
    (with the file's sha256) when every mode it has was mapped."""
    import calibrated                                    # lazy: calibrated imports mission, which imports this module
    notes = [] if notes is None else notes
    best: dict = {}                                       # (model, seq, quant, clock, mode) -> (when, ms per token, path, started)
    for p in calibrated._files(paths):
        try:
            d = json.loads(Path(p).read_text())
            if not isinstance(d, dict) or d.get("schema") != calibrated.SCHEMA:
                notes.append(f"skipped timing file {p}: not a {calibrated.SCHEMA} file")
                continue
            if d.get("task", "image") != "lm":
                notes.append(f"skipped timing file {p}: task {d.get('task')!r} is not an LM timing")
                continue
            if d.get("refused"):
                notes.append(f"skipped timing file {p}: refused run ({d.get('refused_reason')})")
                continue
            if int(d["threads"]) != 4 or int(d["batch"]) != 1:
                notes.append(f"skipped timing file {p}: threads {d['threads']} batch {d['batch']} (LM fits cover threads 4, batch 1)")
                continue
            quant, mode = str(d["quant"]), str(d.get("mode"))
            if quant not in GATED_QUANTS:
                notes.append(f"skipped timing file {p}: quant {quant} is not one of {GATED_QUANTS}")
                continue
            if mode not in ("prefill", "decode"):
                notes.append(f"skipped timing file {p}: unknown mode {mode!r}")
                continue
            seq, mean = int(d["seq"]), float(d["latency_ms_per_frame"]["mean"])
            if not math.isfinite(mean) or mean <= 0 or seq < 1:
                raise ValueError(f"latency mean {mean!r} / seq {seq} is not usable")
            cm = (calibration or {}).get("modes", {}).get(mode)
            if cm is not None:
                mean = cm["scale"] * mean + cm["offset_ms"]
                if not math.isfinite(mean) or mean <= 0:
                    raise ValueError(f"calibrated latency {mean!r} is not usable")
            when, key = _utc(d["started_utc"]), (bare_name(d["model"]), seq, quant, calibrated.record_clock(d), mode)
        except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError) as exc:
            notes.append(f"skipped timing file {p}: {exc}")
            continue
        per_token = mean / seq if mode == "prefill" else mean
        if key not in best or when > best[key][0]:
            best[key] = (when, per_token, str(p), str(d["started_utc"]), cm is not None)
    out = {}
    for (model, seq, quant, clock, mode) in sorted(best):
        k = (model, seq, quant, clock)
        pre, dec = best.get((*k, "prefill")), best.get((*k, "decode"))
        used = [x for x in (pre, dec) if x is not None]
        cal = bool(calibration) and all(x[4] for x in used)
        out[k] = LMTiming(model, seq, quant, clock, pre[1] if pre else None, dec[1] if dec else None,
                          tuple(x[2] for x in used), max(used, key=lambda x: x[0])[3], cal,
                          calibration["sha256"] if cal else None)
    return out
