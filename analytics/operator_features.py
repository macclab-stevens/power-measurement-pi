"""Structural R10 operator descriptors. No measured timing/counter input is read."""
import json
import math
import numpy as np
import pandas as pd
import opdata

CLASSES = ['conv_dw', 'conv_1x1', 'conv_kxk', 'matmul', 'attention', 'norm', 'act', 'pool', 'elementwise', 'memory', 'other']
OP_FEATURES = [f'op_{c}_{v}' for c in CLASSES for v in ['flops', 'bytes', 'calls']] + [
    'op_peak_input_bytes', 'op_gemm_small_flops', 'op_gemm_large_flops', 'op_conv_kernel_work',
    'op_conv_grouped_flops', 'op_pool_input_elements', 'op_copy_bytes', 'op_layout_bytes']


def descriptors(rows):
    """Use an explicit allowlist of structure columns; CPU timings are ignored."""
    out = dict.fromkeys(OP_FEATURES, 0.)
    for r in rows:
        name, shapes = r['name'], json.loads(r['input_shapes'])
        calls = float(r['calls_per_frame'])
        flops, moved, _ = opdata.op_features(name, r['input_shapes'], r['input_dtypes'], r['concrete_inputs'], calls)
        cls = opdata.op_class(name, r['input_shapes'], r['concrete_inputs'])
        for key, value in [('flops', flops), ('bytes', moved), ('calls', calls)]:
            out[f'op_{cls}_{key}'] += value
        out['op_peak_input_bytes'] = max(out['op_peak_input_bytes'], moved / max(calls, 1))
        if cls == 'matmul':
            k = opdata.gemm_k(name, r['input_shapes'])
            out['op_gemm_small_flops' if k <= 64 else 'op_gemm_large_flops'] += flops
        if cls.startswith('conv') and len(shapes) >= 2 and len(shapes[1]) == 4:
            w = shapes[1]
            out['op_conv_kernel_work'] += flops * w[-1] * w[-2]
            if shapes[0][1] > w[1] and cls != 'conv_dw':
                out['op_conv_grouped_flops'] += flops
        if cls == 'pool' and shapes and shapes[0]:
            out['op_pool_input_elements'] += calls * math.prod(shapes[0])
        if any(s in name for s in ('copy', 'clone', 'contiguous', '_to_copy')):
            out['op_copy_bytes'] += moved
        if any(s in name for s in ('cat', 'permute', 'transpose', 'reshape')):
            out['op_layout_bytes'] += moved
    if not all(np.isfinite(list(out.values()))) or min(out.values()) < 0:
        raise ValueError('Invalid structural features')
    return out


def attach(observations, features):
    cols = ['base_model', 'imgsz'] + OP_FEATURES
    if features.duplicated(['base_model', 'imgsz']).any():
        raise ValueError('Duplicate structural descriptor')
    out = observations.merge(features[cols], on=['base_model', 'imgsz'], how='left', validate='many_to_one')
    if out[OP_FEATURES].isna().any().any():
        raise ValueError('Missing structural descriptors')
    return out
