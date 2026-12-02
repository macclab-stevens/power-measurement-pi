"""Mode A candidates (baselines B0-B3, learned M1-M3, physics M4, partially pooled M5) and the novelty distance.

Every candidate has `fit(train, target, params) -> self` and `predict(test) -> np.ndarray` (positive
values in the target's unit). `fit` only sees the rows it is given and never mutates them; `predict`
before `fit` raises ValueError. Learned candidates fit log(target) and return exp(prediction).
`rig_nov` is derived from the `rig` column (1 if "nov2026") wherever FEATURES are assembled.
M5Pooled is M4Physics plus one log-space offset per architecture family (`FAMILY`), latency and power separately: a
model whose family has training siblings inherits their shrunken mean log residual, a model of a family with no
training model is predicted by plain M4Physics.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import settings

FEATURES = ["log_macs", "log_params", "log_weight_bytes", "log_act_bytes", "depth", "frac_macs_conv",
            "frac_macs_linear", "frac_macs_norm", "frac_macs_act", "frac_macs_pool", "frac_macs_other",
            "imgsz", "batch", "threads", "cpu_ghz", "is_int8", "is_fp16", "n_quantized_modules"]
# R2: FEATURES minus the collinear / uninformative log_weight_bytes and frac_macs_other, plus the a priori
# physics features v2f = V_core(f)^2 * f and log_n_calls (hook calls per image). M1Ridge and M2Trees use it.
FEATURES_R2 = [f for f in FEATURES if f not in ("log_weight_bytes", "frac_macs_other")] + ["v2f", "log_n_calls"]
RIG_FEATURE = "rig_nov"
B3_FEATURES = ["log_macs", "log_params", "cpu_ghz", "threads", "batch", "is_int8", "is_fp16"]
TARGETS = ("energy_mJ", "latency_ms", "mean_P_W")
SD_FLOOR = 1e-6


def _need_fit(model, attr: str = "_fitted"):
    if not getattr(model, attr, False):
        raise ValueError(f"{type(model).__name__}.predict called before fit")


def _check_target(target: str):
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; expected one of {TARGETS}")


def _log_target(train: pd.DataFrame, target: str) -> np.ndarray:
    y = train[target].to_numpy(float)
    if len(y) == 0 or not np.all(np.isfinite(y)) or np.any(y <= 0):
        raise ValueError(f"target {target} must be finite and positive on a non-empty training set")
    return np.log(y)


def feature_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Design matrix for `cols`; the pseudo-column `rig_nov` is derived from `rig`."""
    out = {}
    for c in cols:
        if c == RIG_FEATURE:
            out[c] = (df["rig"] == "nov2026").astype(float).to_numpy()
        else:
            out[c] = df[c].to_numpy(float)
    return np.column_stack([out[c] for c in cols]) if len(df) else np.empty((0, len(cols)))


def _nearest_clock(available, mhz: float) -> float:
    """Clock in `available` with the smallest |difference| to `mhz`; ties go to the lower clock."""
    return min((abs(float(a) - float(mhz)), float(a)) for a in set(available))[1]


# ---- novelty ----------------------------------------------------------------------------------
def _standardised(desc: pd.DataFrame, train_models: list[str]) -> pd.DataFrame:
    """desc standardised with mean/SD (population, floor 1e-6) over the training models only."""
    tm = list(dict.fromkeys(train_models))
    if not tm:
        raise ValueError("novelty distance needs at least one training model")
    missing = [m for m in tm if m not in desc.index]
    if missing:
        raise ValueError(f"no descriptor for training models {missing}")
    base = desc.loc[tm].to_numpy(float)
    mu, sd = base.mean(axis=0), np.maximum(base.std(axis=0), SD_FLOOR)
    return pd.DataFrame((desc.to_numpy(float) - mu) / sd, index=desc.index, columns=desc.columns)


def novelty_distances(desc: pd.DataFrame, test_model: str, train_models: list[str]) -> pd.Series:
    """Euclidean distance (training-standardised descriptor space) from test_model to each training model."""
    if test_model not in desc.index:
        raise ValueError(f"no descriptor for test model {test_model!r}")
    z = _standardised(desc, train_models)
    tm = list(dict.fromkeys(train_models))
    d = np.sqrt(((z.loc[tm].to_numpy() - z.loc[test_model].to_numpy()) ** 2).sum(axis=1))
    return pd.Series(d, index=tm)


def novelty_distance(desc: pd.DataFrame, test_model: str, train_models: list[str]) -> float:
    """Minimum distance from test_model to any training model (0 if it is one of them)."""
    if test_model in set(train_models):
        _standardised(desc, train_models)
        return 0.0
    return float(novelty_distances(desc, test_model, train_models).min())


# ---- baselines --------------------------------------------------------------------------------
class B0Median:
    """Median of the training target."""

    def fit(self, train, target, params=None):
        _check_target(target)
        _log_target(train, target)
        self.value_ = float(np.median(train[target].to_numpy(float)))
        self._fitted = True
        return self

    def predict(self, test):
        _need_fit(self)
        return np.full(len(test), self.value_)


class B1MacsProportional:
    """c(clock) * macs, c = median(target / macs) at the clock (nearest clock if absent). For
    mean_P_W: the per-clock median power, no MAC scaling."""

    def fit(self, train, target, params=None):
        _check_target(target)
        _log_target(train, target)
        self.power_ = target == "mean_P_W"
        y = train[target].to_numpy(float)
        v = y if self.power_ else y / train["macs"].to_numpy(float)
        self.c_ = {float(k): float(np.median(g)) for k, g in pd.Series(v).groupby(train["cpu_mhz"].to_numpy(float))}
        self._fitted = True
        return self

    def predict(self, test):
        _need_fit(self)
        mhz = test["cpu_mhz"].to_numpy(float)
        c = np.array([self.c_[_nearest_clock(self.c_, m)] for m in mhz])
        return c if self.power_ else c * test["macs"].to_numpy(float)


class B2NearestModel:
    """Target of the most similar training configuration, scaled by macs ratio (energy, latency)."""
    LEVELS = [["imgsz", "batch", "threads", "cpu_mhz", "precision"], ["imgsz", "batch", "cpu_mhz", "precision"],
              ["imgsz", "cpu_mhz", "precision"], ["imgsz", "cpu_mhz"]]
    COLS = ["base_model", "imgsz", "batch", "threads", "cpu_mhz", "precision", "macs"]

    def __init__(self, desc: pd.DataFrame):
        self.desc = desc

    def fit(self, train, target, params=None):
        _check_target(target)
        _log_target(train, target)
        self.target_ = target
        self.train_ = train[self.COLS + [target]].reset_index(drop=True).copy()
        self.models_ = list(dict.fromkeys(self.train_["base_model"]))
        self.z_ = _standardised(self.desc, self.models_)   # standardised over the training models only
        self._fitted = True
        return self

    def _candidates(self, row) -> pd.DataFrame:
        t = self.train_
        for cols in self.LEVELS:
            m = np.ones(len(t), bool)
            for c in cols:
                m &= (t[c] == row[c]).to_numpy()
            if m.any():
                return t[m]
        same = t[t["imgsz"] == row["imgsz"]]
        pool = same if len(same) else t   # last resort: no training row at this imgsz
        return pool[pool["cpu_mhz"] == _nearest_clock(pool["cpu_mhz"], row["cpu_mhz"])]

    def predict(self, test):
        _need_fit(self)
        out = []
        for _, row in test.iterrows():
            cand = self._candidates(row)
            if row["base_model"] not in self.z_.index:
                raise ValueError(f"no descriptor for test model {row['base_model']!r}")
            names = list(dict.fromkeys(cand["base_model"]))
            dist = np.sqrt(((self.z_.loc[names].to_numpy() - self.z_.loc[row["base_model"]].to_numpy()) ** 2).sum(axis=1))
            best = names[int(np.argmin(dist))]   # ties: first in training order
            nn = cand[cand["base_model"] == best]
            v = nn[self.target_].to_numpy(float)
            if self.target_ != "mean_P_W":
                v = v * float(row["macs"]) / nn["macs"].to_numpy(float)
            out.append(float(np.median(v)))   # several rows of the nearest model: median
        return np.array(out)


class B3LogLinear:
    """OLS of log(target) on B3_FEATURES."""

    def fit(self, train, target, params=None):
        _check_target(target)
        y = _log_target(train, target)
        self.model_ = LinearRegression().fit(feature_matrix(train, B3_FEATURES), y)
        self.coef_, self.intercept_ = self.model_.coef_, float(self.model_.intercept_)
        self._fitted = True
        return self

    def predict(self, test):
        _need_fit(self)
        return np.exp(self.model_.predict(feature_matrix(test, B3_FEATURES)))


# ---- learned models ---------------------------------------------------------------------------
ALL_FEATURES = FEATURES_R2 + [RIG_FEATURE]
R1_ALL_FEATURES = FEATURES + [RIG_FEATURE]   # what a model pickled before R2 (no `features_` attribute) was fitted on
HOOK_FEATURES = ["hooks_on", "hooks_log_calls"]   # R3: layer hooks on (every cell before v3) or off


def hooks_vary(train: pd.DataFrame) -> bool:
    """True when the training rows hold both hooks-on and hooks-off configurations (v3 calibration pairs). Only then do
    the hook features enter a fit: on an all-hooks-on table they are a constant and a copy of log_n_calls, and R2
    stays exactly as it was."""
    return "hooks_on" in train.columns and train["hooks_on"].nunique() > 1


ATTN_FEATURE = "frac_attn"   # R3: share of the whole-model MACs the layer table misses (attention matrix products)
ATTN_VARY = 0.02


def attn_present(train: pd.DataFrame) -> bool:
    """True when some training row has attention compute the layer table misses (frac_attn > ATTN_VARY). Only then does
    the attention term enter a fit; R2's models (all CNNs and YOLO v8 / 11) stay exactly as they were."""
    return ATTN_FEATURE in train.columns and float(train[ATTN_FEATURE].max()) > ATTN_VARY


def features_for(train: pd.DataFrame) -> list[str]:
    """M1 / M2 feature list for a training frame: ALL_FEATURES, plus HOOK_FEATURES when `hooks_vary` and frac_attn when
    `attn_present`."""
    return (list(ALL_FEATURES) + (HOOK_FEATURES if hooks_vary(train) else [])
            + ([ATTN_FEATURE] if attn_present(train) else []))


class M1Ridge:
    """StandardScaler + Ridge on FEATURES_R2 + rig_nov, fitted to log(target); params: alpha (default 1)."""

    def fit(self, train, target, params=None):
        _check_target(target)
        y = _log_target(train, target)
        alpha = float((params or {}).get("alpha", 1.0))
        self.model_ = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        self.features_ = features_for(train)
        self.model_.fit(feature_matrix(train, self.features_), y)
        self._fitted = True
        return self

    def predict(self, test):
        _need_fit(self)
        return np.exp(self.model_.predict(feature_matrix(test, getattr(self, "features_", R1_ALL_FEATURES))))


class M2Trees:
    """HistGradientBoostingRegressor on FEATURES_R2 + rig_nov, fitted to log(target). `seed` becomes the
    estimator's random_state (default: the config.toml seed); a `random_state` in params wins."""

    def __init__(self, seed: int | None = None):
        self.seed = seed

    def fit(self, train, target, params=None):
        _check_target(target)
        y = _log_target(train, target)
        p = {"random_state": settings.seed() if self.seed is None else self.seed, **(params or {})}
        self.features_ = features_for(train)
        self.model_ = HistGradientBoostingRegressor(**p).fit(feature_matrix(train, self.features_), y)
        self._fitted = True
        return self

    def predict(self, test):
        _need_fit(self)
        return np.exp(self.model_.predict(feature_matrix(test, getattr(self, "features_", R1_ALL_FEATURES))))


class M3Factored:
    """latency_hat * power_hat (ms x W = mJ). params = {"latency": {"name", "params"}, "power": {...}},
    each part M1Ridge or M2Trees, fitted on latency_ms and mean_P_W of the same training rows."""
    PARTS = ("M1Ridge", "M2Trees")

    def __init__(self, seed: int | None = None):
        self.seed = seed   # handed to an M2Trees part

    def fit(self, train, target, params=None):
        if target != "energy_mJ":
            raise ValueError("M3Factored is only valid for target energy_mJ")
        params = params or {}
        parts = {}
        for key, tgt in (("latency", "latency_ms"), ("power", "mean_P_W")):
            spec = params.get(key)
            if not spec or spec.get("name") not in self.PARTS:
                raise ValueError(f"M3Factored params[{key!r}] must name one of {self.PARTS}")
            part = M2Trees(self.seed) if spec["name"] == "M2Trees" else CANDIDATES[spec["name"]]()
            parts[key] = part.fit(train, tgt, spec.get("params") or {})
        self.latency_, self.power_ = parts["latency"], parts["power"]
        self._fitted = True
        return self

    def predict(self, test):
        _need_fit(self)
        return self.latency_.predict(test) * self.power_.predict(test)


def _row_weights(train: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """sqrt of the squared-error weight of each training row: 1/y (a relative error) times
    1/sqrt(rows of its base model), so every base model carries the same total weight whatever its row count."""
    n = train.groupby("base_model")["base_model"].transform("size").to_numpy(float)
    return 1.0 / (y * np.sqrt(n))


class M4Physics:
    """Physics-structured model; all three targets, fitted to the raw (not log) target.

    latency_ms: non-negative least squares on additive cost terms, with u = 1/cpu_ghz and s = threads**beta,
      [macs*u/s*(1-is_q), macs*u/s*is_int8, macs*u/s*is_fp16, act_bytes*u/s, n_module_calls*u, 1]
    (is_q = is_int8 or is_fp16); rows are scaled by `_row_weights`. params: beta (default 1).
    mean_P_W: ridge of mean_P_W on [v2f, v2f*threads, v2f*frac_macs_conv, v2f*log(act_bytes/macs), rig_nov,
      is_int8, is_fp16] (standardised, unpenalised intercept), sample weights `_row_weights`**2 (scaled to
    mean 1 so alpha is comparable). params: alpha (default 1).
    energy_mJ: latency_hat * power_hat; params = {"latency": {"beta"}, "power": {"alpha"}} (each optional).
    Deterministic: takes no seed."""
    LAT_TERMS = ["macs_fp32", "macs_int8", "macs_fp16", "act_bytes", "n_calls", "const"]
    PWR_TERMS = ["v2f", "v2f_threads", "v2f_conv", "v2f_log_ai", "rig_nov", "is_int8", "is_fp16"]
    FLOOR = 1e-9

    @staticmethod
    def latency_design(df: pd.DataFrame, beta: float, hooks: bool = False, attn: bool = False) -> np.ndarray:
        """`hooks` (R3, set when the training rows hold hooks-on and hooks-off configurations) adds the term
        n_module_calls*u*hooks_on: the per-call cost of the layer hooks, beside the per-call dispatch cost every run pays."""
        u = 1.0 / df["cpu_ghz"].to_numpy(float)
        s = df["threads"].to_numpy(float) ** beta
        macs, act = df["macs"].to_numpy(float), df["act_bytes"].to_numpy(float)
        i8, f16 = df["is_int8"].to_numpy(float), df["is_fp16"].to_numpy(float)
        m = macs * u / s
        calls = df["n_module_calls"].to_numpy(float) * u
        cols = [m * (1 - i8 - f16), m * i8, m * f16, act * u / s, calls, np.ones(len(df))]
        if hooks:
            cols.insert(5, calls * df["hooks_on"].to_numpy(float))
        if attn:                                   # R3: attention matrix products, at their own cost per MAC
            cols.insert(-1, df["macs_attn"].to_numpy(float) * u / s)
        return np.column_stack(cols)

    @staticmethod
    def power_design(df: pd.DataFrame, hooks: bool = False, mem_terms: bool = False) -> np.ndarray:
        """`hooks` (R3) adds hooks_on: while the single-threaded hooks run, the other cores wait, which lowers power.
        `mem_terms` (R7, opt-in at fit time) appends v2f*(log_weight_bytes - log_macs), the memory-bound share of the work,
        and v2f*is_int8; both come last so the columns of an old fit keep their places."""
        v2f = df["v2f"].to_numpy(float)
        cols = [v2f, v2f * df["threads"].to_numpy(float), v2f * df["frac_macs_conv"].to_numpy(float),
                v2f * (df["log_act_bytes"].to_numpy(float) - df["log_macs"].to_numpy(float)),
                feature_matrix(df, [RIG_FEATURE])[:, 0], df["is_int8"].to_numpy(float), df["is_fp16"].to_numpy(float)]
        if hooks:
            cols.append(df["hooks_on"].to_numpy(float))
        if mem_terms:
            v2f_ = df["v2f"].to_numpy(float)
            cols += [v2f_ * (df["log_weight_bytes"].to_numpy(float) - df["log_macs"].to_numpy(float)),
                     v2f_ * df["is_int8"].to_numpy(float)]
        return np.column_stack(cols)

    def fit(self, train, target, params=None):
        _check_target(target)
        params = params or {}   # the parts check their own targets; energy_mJ itself is never read
        self.target_ = target
        self.hooks_ = hooks_vary(train)
        self.attn_ = attn_present(train)
        if target in ("latency_ms", "energy_mJ"):
            lat = params.get("latency", {}) if target == "energy_mJ" else params
            self._fit_latency(train, float(lat.get("beta", 1.0)))
        if target in ("mean_P_W", "energy_mJ"):
            pw = params.get("power", {}) if target == "energy_mJ" else params
            self.mem_terms_ = bool(pw.get("mem_terms", params.get("mem_terms", False)))   # R7: opt-in power terms
            if self.mem_terms_:
                self._check_converted(train)
            self._fit_power(train, float(pw.get("alpha", 1.0)))
        self._fitted = True
        return self

    @staticmethod
    def _check_converted(train):
        """mem_terms read log_weight_bytes, which static.py sets to 4 x params for every row: refuse a table where a
        non-fp32 row still has that value (it would train on fp32 bytes and predict on converted ones)."""
        if "params" not in train.columns or "precision" not in train.columns:
            return
        bad = (train["precision"] != "fp32") & np.isclose(train["weight_bytes"].to_numpy(float), 4 * train["params"].to_numpy(float))
        if bad.any():
            raise ValueError(f"M4Physics mem_terms: {int(bad.sum())} non-fp32 training row(s) have weight_bytes == 4 x params "
                             "(table not converted); build the table with tables.mode_a_table(..., precision_bytes=True)")

    def _fit_latency(self, train, beta):
        y = train["latency_ms"].to_numpy(float)
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            raise ValueError("latency_ms must be finite and positive on the training set")
        w = _row_weights(train, y)
        A = self.latency_design(train, beta, self.hooks_, self.attn_) * w[:, None]
        if not np.isfinite(A).all():
            raise ValueError("M4Physics latency design has non-finite values (macs, act_bytes, n_module_calls, "
                             "cpu_ghz, threads must be finite)")
        scale = np.maximum(np.linalg.norm(A, axis=0), self.FLOOR)   # positive column scaling keeps the constraint set
        coef, _ = nnls(A / scale, y * w)
        self.beta_, self.lat_coef_ = beta, coef / scale

    def _fit_power(self, train, alpha):
        y = train["mean_P_W"].to_numpy(float)
        if not np.all(np.isfinite(y)) or np.any(y <= 0):
            raise ValueError("mean_P_W must be finite and positive on the training set")
        sw = _row_weights(train, y) ** 2
        sw = sw / sw.mean()
        self.pwr_model_ = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        self.pwr_model_.fit(self.power_design(train, self.hooks_, self.mem_terms_), y, ridge__sample_weight=sw)
        self.alpha_ = alpha

    def predict_latency(self, test):
        return np.maximum(self.latency_design(test, self.beta_, getattr(self, "hooks_", False), getattr(self, "attn_", False))
                          @ self.lat_coef_, self.FLOOR)

    def predict_power(self, test):
        return np.maximum(self.pwr_model_.predict(self.power_design(
            test, getattr(self, "hooks_", False), getattr(self, "mem_terms_", False))), self.FLOOR)

    def predict(self, test):
        _need_fit(self)
        if self.target_ == "latency_ms":
            return self.predict_latency(test)
        if self.target_ == "mean_P_W":
            return self.predict_power(test)
        return self.predict_latency(test) * self.predict_power(test)


# R4: architecture families (a base model not listed is its own family)
FAMILY: dict[str, str] = {
    **{m: "yolo" for m in ("yolov8n", "yolov8s", "yolov8m", "yolo11n", "yolo11s", "yolo11m", "yolo12n", "yolo12s", "yolo12m", "yolov8l")},
    **{m: "mobile" for m in ("mbv3", "mbv3l", "mbv2", "shufv2", "effb0", "effb1", "effb2",   # inverted-residual / depthwise CNNs
                             "shufv2x05", "shufv2x15", "mnasnet10",                           # R5: v5 and lockbox 4
                             "mnasnet05", "effv2s")},                                         # R6: lockbox 5
    **{m: "regnet" for m in ("regnetx400", "regnety800")},
    **{m: "resnet" for m in ("resnet18", "resnet34", "resnet50", "resnext50")},
    **{m: "convnext" for m in ("convnextt", "convnexts")},
    **{m: "vit" for m in ("vitb16", "vitb32", "vitl32")},
    **{m: "swin" for m in ("swint", "swins", "swinv2t")},
    **{m: "squeezenet" for m in ("squeezenet11", "squeezenet10")},
    "maxvitt": "maxvit",
}


def family_of(model: str) -> str:
    """Architecture family of a base model: `FAMILY[model]`, or the model's own name when it is not listed."""
    return FAMILY.get(model, model)


def family_offsets(train: pd.DataFrame, y: np.ndarray, yhat: np.ndarray, lam: float) -> dict[str, float]:
    """Shrunken family offsets in log space: b_f = (sum over the training base models m of f of rho_m) / (n_f + lam),
    rho_m the mean over m's rows of log y - log yhat and n_f the number of training base models of f (each counts once
    whatever its row count). Only families with a training model appear."""
    r = pd.Series(np.log(np.asarray(y, float)) - np.log(np.asarray(yhat, float)))
    rho = r.groupby(train["base_model"].to_numpy()).mean()
    fam = pd.Series([family_of(m) for m in rho.index], index=rho.index)
    return {f: float(rho[fam == f].sum() / ((fam == f).sum() + lam)) for f in sorted(set(fam))}


class M5Pooled(M4Physics):
    """M4Physics with partial pooling over architecture families, for all three targets.

    The M4Physics part is fitted on the training rows (latency NNLS, power ridge; same params beta / alpha). Each training
    base model's mean in-sample log residual rho_m = mean(log y - log yhat_M4) gives the family offset
    b_f = sum_{m in f} rho_m / (n_f + lam) (`family_offsets`), applied as yhat_M4 * exp(b_family_of(model)), b = 0 for a
    family without a training model. The latency and power parts have their own offsets; energy_mJ is their product.
    params: latency_ms {"beta", "lam"}, mean_P_W {"alpha", "lam"} (lam default 1), energy_mJ {"latency": {...}, "power": {...}}.
    Deterministic: takes no seed. predict needs a `base_model` column."""

    def fit(self, train, target, params=None):
        params = params or {}
        if target == "energy_mJ":
            lat, pw = params.get("latency", {}), params.get("power", {})
        else:
            lat = pw = params
        self.lam_lat_, self.lam_pwr_ = float(lat.get("lam", 1.0)), float(pw.get("lam", 1.0))
        if self.lam_lat_ < 0 or self.lam_pwr_ < 0:
            raise ValueError("M5Pooled lam must be non-negative")
        return super().fit(train, target, params)

    def _fit_latency(self, train, beta):
        super()._fit_latency(train, beta)
        self.lat_offset_ = family_offsets(train, train["latency_ms"].to_numpy(float),
                                          M4Physics.predict_latency(self, train), self.lam_lat_)

    def _fit_power(self, train, alpha):
        super()._fit_power(train, alpha)
        self.pwr_offset_ = family_offsets(train, train["mean_P_W"].to_numpy(float),
                                          M4Physics.predict_power(self, train), self.lam_pwr_)

    @staticmethod
    def _shift(test: pd.DataFrame, offsets: dict[str, float]) -> np.ndarray:
        return np.exp([offsets.get(family_of(m), 0.0) for m in test["base_model"]])

    def predict_latency(self, test):
        return M4Physics.predict_latency(self, test) * self._shift(test, self.lat_offset_)

    def predict_power(self, test):
        return M4Physics.predict_power(self, test) * self._shift(test, self.pwr_offset_)


class ExtrapolationGuard:
    """R6 `AUTO_R6` model: `inner` (AUTO's chosen model) on rows whose `macs` lie inside [macs_lo, macs_hi] (the range over the
    training rows), `physics` (M4Physics) on every other row, including a non-finite `macs`. Both are fitted models; the
    guard fits nothing itself. Plain attributes only, so it pickles with the models it holds."""

    def __init__(self, inner, physics, macs_lo: float, macs_hi: float):
        self.inner, self.physics = inner, physics
        self.macs_lo, self.macs_hi = float(macs_lo), float(macs_hi)

    def extrapolated(self, test) -> np.ndarray:
        """True where the row's macs are outside the training range (or not finite)."""
        m = np.asarray(test["macs"], float)
        return ~((m >= self.macs_lo) & (m <= self.macs_hi))

    def predict(self, test):
        out = np.asarray(self.inner.predict(test), float).copy()
        out_of_range = self.extrapolated(test)
        if out_of_range.any():
            out[out_of_range] = np.asarray(self.physics.predict(test), float)[out_of_range]
        return out


class M6OpSum:
    """R7 per-operator latency: the latency of a model is the sum of per-op costs learned from the Pi op profiles (latency only).

    `fit(train, "latency_ms", {"beta"})` takes the normalized training frame of `opdata.load_profiles` (one row per op plus one
    `dispatch` row per profile; columns base_model, clock_mhz, threads, op_class, flops, bytes, calls, total_calls, time_ms), NOT
    a Mode A configuration table. Per op class c, non-negative least squares on the normalized per-op times:
      time = a_c*flops/(GHz*threads**beta) + b_c*bytes/GHz + c_c*calls/GHz,
    plus one per-call dispatch cost: dispatch_ms = d*total_calls/GHz (the `dispatch` rows). Columns are scaled before the NNLS
    (flops and bytes differ by many orders of magnitude); a class absent from the training profiles costs 0 (reported by `unseen_classes`).
    `predict(test)` reads base_model, imgsz, threads, cpu_ghz and, if present, quant (default fp32) of each configuration row,
    gets its op graph from the injected `store` (opdata.OpGraphStore: has/get(base_model, imgsz, quant)) and returns the sum over
    that graph, so a row with no graph is NaN (never a guess) and the caller counts those. Deterministic, takes no seed.
    Registered in CANDIDATES/GRIDS but in no AUTO candidate list: it needs a store and profile frames."""
    FLOOR = 1e-9

    def __init__(self, store=None):
        self.store = store

    @staticmethod
    def _design(flops, nbytes, calls, ghz, threads, beta) -> np.ndarray:
        return np.column_stack([flops / (ghz * threads ** beta), nbytes / ghz, calls / ghz])

    def fit(self, train, target, params=None):
        if target != "latency_ms":
            raise ValueError(f"M6OpSum predicts latency_ms only, not {target!r}")
        beta = float((params or {}).get("beta", 1.0))
        finite = np.isfinite(train["clock_mhz"].to_numpy(float))
        self.n_dropped_ = int((~finite).sum())
        if self.n_dropped_:
            warnings.warn(f"M6OpSum.fit: dropped {self.n_dropped_} training rows with a non-finite clock_mhz (of {len(train)})")
        d = train[finite]
        ops, disp = d[d["op_class"] != "dispatch"], d[d["op_class"] == "dispatch"]
        if ops.empty:
            raise ValueError("M6OpSum needs at least one profiled op with a finite clock")
        coef = {}
        for cls, g in ops.groupby("op_class", sort=True):
            A = self._design(g["flops"].to_numpy(float), g["bytes"].to_numpy(float), g["calls"].to_numpy(float),
                             g["clock_mhz"].to_numpy(float) / 1000.0, g["threads"].to_numpy(float), beta)
            y = g["time_ms"].to_numpy(float)
            if not (np.isfinite(A).all() and np.isfinite(y).all()):
                raise ValueError(f"M6OpSum: non-finite features or times in op class {cls!r}")
            scale = np.maximum(np.linalg.norm(A, axis=0), self.FLOOR)
            coef[cls] = nnls(A / scale, y)[0] / scale
        x = (disp["total_calls"].to_numpy(float) / (disp["clock_mhz"].to_numpy(float) / 1000.0))
        self.dispatch_coef_ = float(max(0.0, x @ disp["time_ms"].to_numpy(float) / (x @ x))) if len(x) and (x @ x) > 0 else 0.0
        self.coef_, self.beta_, self.train_models_ = coef, beta, sorted(d["base_model"].unique())
        self._fitted = True
        return self

    def unseen_classes(self, graph) -> list[str]:
        """Op classes of an op graph with non-zero flops, bytes or calls that have no fitted coefficient (they cost 0 in `predict`)."""
        used = graph[(graph["flops"] != 0) | (graph["bytes"] != 0) | (graph["calls"] != 0)]
        return sorted(set(used["op_class"]) - set(self.coef_))

    def predict(self, test):
        """Latency per row; NaN without an op graph. `unseen_classes_` (list per row, aligned with `test`) is set as a side effect."""
        _need_fit(self)
        if self.store is None:
            raise ValueError("M6OpSum.predict needs an op-graph store (M6OpSum(store=opdata.OpGraphStore(...)))")
        quant = test["quant"].to_numpy(object) if "quant" in test else np.full(len(test), "fp32", object)
        cache: dict = {}
        out = np.full(len(test), np.nan)
        self.unseen_classes_ = [[] for _ in range(len(test))]
        for i, (m, s, q, T, g) in enumerate(zip(test["base_model"], test["imgsz"], quant, test["threads"].to_numpy(float),
                                                 test["cpu_ghz"].to_numpy(float))):
            k = (m, int(s), q)
            if k not in cache:
                cache[k] = self.store.get(*k) if self.store.has(*k) else None
            ops = cache[k]
            if ops is None:
                continue
            self.unseen_classes_[i] = self.unseen_classes(ops)
            t = self.dispatch_coef_ * float(ops["calls"].sum()) / g
            for cls, o in ops.groupby("op_class", sort=False):
                c = self.coef_.get(cls)
                if c is not None:
                    t += float(self._design(o["flops"].sum(), o["bytes"].sum(), o["calls"].sum(), g, T, self.beta_)[0] @ c)
            out[i] = t
        return out


CANDIDATES: dict[str, type] = {"B0Median": B0Median, "B1MacsProportional": B1MacsProportional,
                               "B2NearestModel": B2NearestModel, "B3LogLinear": B3LogLinear,
                               "M1Ridge": M1Ridge, "M2Trees": M2Trees, "M3Factored": M3Factored,
                               "M4Physics": M4Physics, "M5Pooled": M5Pooled, "M6OpSum": M6OpSum}

GRIDS: dict[str, list[dict] | dict | None] = {
    "B0Median": [{}], "B1MacsProportional": [{}], "B2NearestModel": [{}], "B3LogLinear": [{}],
    "M1Ridge": [{"alpha": float(a)} for a in np.logspace(-2, 4, 7)],
    "M2Trees": [{"max_depth": d, "learning_rate": lr, "max_iter": it, "min_samples_leaf": leaf}
                for d, lr, it, leaf in itertools.product([2, 3, 4], [0.05, 0.1], [100, 300], [3, 5])],
    "M3Factored": None,   # the runner chooses the latency and power parts
    # M4Physics is per target: beta of the latency NNLS, alpha of the power ridge; energy picks both parts
    "M4Physics": {"latency_ms": [{"beta": b} for b in (0.5, 0.75, 1.0)],
                  "mean_P_W": [{"alpha": float(a)} for a in (0.01, 0.1, 1, 10, 100)],
                  "energy_mJ": None},
    # M5Pooled: the M4Physics grid times the shrinkage lam of the family offsets; energy picks both parts
    "M5Pooled": {"latency_ms": [{"beta": b, "lam": float(lam)} for b, lam in itertools.product((0.5, 0.75, 1.0), (0.5, 1, 2, 4))],
                 "mean_P_W": [{"alpha": float(a), "lam": float(lam)} for a, lam in itertools.product((0.01, 0.1, 1, 10, 100), (0.5, 1, 2, 4))],
                 "energy_mJ": None},
    # M6OpSum: latency only, beta of the flops term (threads**beta)
    "M6OpSum": {"latency_ms": [{"beta": b} for b in (0.5, 0.75, 1.0)], "mean_P_W": None, "energy_mJ": None},
}


def grid_for(grids: dict, name: str, target: str) -> list[dict]:
    """The grid points of candidate `name` for `target`: `grids[name]`, or `grids[name][target]` for a
    candidate (M4Physics, M5Pooled) whose grid is per target. ValueError if there is none."""
    g = grids[name]
    if isinstance(g, dict):
        g = g.get(target)
    if not g:
        raise ValueError(f"{name} has no grid for target {target!r}")
    return g
