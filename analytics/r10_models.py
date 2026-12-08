"""R10 candidate: operator-aware positive runtime and independent power model."""
import numpy as np
from scipy.optimize import nnls
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import mode_a_models as mm
import optimization as opt
import probabilistic as p
from operator_features import OP_FEATURES, CLASSES


def register_families():
    # New identifiers only; original training taxonomy is unchanged.
    mm.FAMILY.update(convnextbase='convnext', effb4='mobile', yolov8x='yolo', densenet169='densenet121')


def residual_features(df, target):
    return np.column_stack([opt.features(df, target), np.log1p(df[OP_FEATURES].to_numpy(float))])


def runtime_design(df):
    f = df.cpu_ghz.to_numpy(float)
    blocks = []
    # CPU work / clock, movement with a clock-independent floor, and dispatch.
    for cls in CLASSES:
        blocks += [df[f'op_{cls}_flops'].to_numpy(float) / f,
                   df[f'op_{cls}_bytes'].to_numpy(float),
                   df[f'op_{cls}_calls'].to_numpy(float) / f]
    blocks += [df.weight_bytes.to_numpy(float), df.act_bytes.to_numpy(float),
               df.op_peak_input_bytes.to_numpy(float),
               df.op_pool_input_elements.to_numpy(float) / f,
               df.op_gemm_small_flops.to_numpy(float) / f,
               df.op_conv_grouped_flops.to_numpy(float) / f,
               np.ones(len(df))]
    return np.column_stack(blocks)


class Candidate:
    def __init__(self, length=3.):
        self.length = float(length)

    def fit(self, observations):
        df = p.collapse(observations)
        x = runtime_design(df)
        y = df.latency_ms.to_numpy(float)
        w = mm._row_weights(df, y)
        self.norms = np.maximum(np.linalg.norm(x * w[:, None], axis=0), 1e-12)
        xw = x * w[:, None] / self.norms
        # Fixed ridge penalty, not searched on outer data or calibration.
        self.coef = nnls(np.vstack([xw, np.sqrt(.1) * np.eye(x.shape[1])]),
                         np.r_[y * w, np.zeros(x.shape[1])], maxiter=20000)[0] / self.norms
        self.power = opt.Hierarchy('mean_P_W').fit(observations)
        self.scalers, self.models = {}, {}
        anchors = {'latency_ms': np.maximum(x @ self.coef, 1e-6), 'mean_P_W': self.power.predict(df)}
        for target in anchors:
            self.scalers[target] = StandardScaler().fit(residual_features(df, target))
            xx = self.scalers[target].transform(residual_features(df, target))
            residual = np.log(df[target].to_numpy(float) / anchors[target])
            kernel = Matern(self.length, length_scale_bounds='fixed', nu=1.5) + WhiteKernel(.1, noise_level_bounds='fixed')
            model = GaussianProcessRegressor(kernel=kernel, optimizer=None, normalize_y=True, alpha=1e-8)
            self.models[target] = model.fit(xx, residual)
        return self

    def predict(self, df):
        anchors = {'latency_ms': np.maximum(runtime_design(df) @ self.coef, 1e-6), 'mean_P_W': self.power.predict(df)}
        result = {}
        for target, anchor in anchors.items():
            residual = self.models[target].predict(self.scalers[target].transform(residual_features(df, target)))
            result[target] = anchor * np.exp(np.clip(residual, -20, 20))
        result['energy_mJ'] = result['latency_ms'] * result['mean_P_W']
        return result
