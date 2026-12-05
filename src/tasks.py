"""Task adapters — turn ANY PyTorch model family into the harness's shape.

A TaskAdapter isolates the three model-specific concerns from the measurement
core (run.py):
  * what the executable nn.Module is (hooks_root),
  * the fixture(s) — the input tensor(s) that drive one unit of work per mode,
  * the oracle — a per-task sanity check that the model is genuinely working
    (replaces the object-detection conf check that used to gate everything).

Two canonical drivers (per the adversarial review):
  * ImageTask  — one image tensor in, one forward out. Covers classification
    (arbitrary nn.Module) and object detection (ultralytics YOLO `.model`,
    with optional --check-image object-conf oracle).
  * TokenLMTask — causal language model with two work modes: PREFILL (full
    prompt forward) and DECODE (single token). Ships a self-contained MiniGPT
    (torch-only, exercises int64 embeddings, LayerNorm, nn.MultiheadAttention
    multi-tensor leaves) plus an optional transformers path.

Adding a new model family later = one small adapter file; no data-plane change.
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
import time

import torch
import torch.nn as nn


def finite_ok(out) -> bool:
    """True if the tensor output is finite and non-empty (sanity for a forward)."""
    flatten = []
    def walk(x):
        if isinstance(x, (list, tuple)):
            for y in x:
                walk(y)
        elif isinstance(x, torch.Tensor):
            flatten.append(x)
        elif x is None:
            pass
        else:
            pass
    walk(out)
    if not flatten:
        return False
    for t in flatten:
        if t.numel() == 0 or not bool(torch.isfinite(t).all()):
            return False
    return True


def _no_step(name: str):  # noqa: ARG001 - default step sink (PMIC mode, tests)
    return contextlib.nullcontext()


class TaskAdapter:
    """`step` is a context-manager factory, step(name), set by run.py to EventLog.step in
    monsoon mode; adapters wrap each sub-phase of one iteration in it."""
    name = "base"
    step = staticmethod(_no_step)

    def load(self, model, opt) -> "TaskAdapter":
        raise NotImplementedError

    @property
    def module(self) -> nn.Module:
        raise NotImplementedError

    def modes(self) -> list[str]:
        return ["forward"]

    def run_one(self, mode: str):
        raise NotImplementedError

    def oracle(self) -> bool:
        return True


# --------------------------------------------------------------------------
# Input frames (image task)
# --------------------------------------------------------------------------
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rgb(path: str):
    """Decode an image file to a contiguous uint8 HWC RGB array; ValueError if unreadable."""
    import cv2
    import numpy as np
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"cannot read image {path!r}")
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _to_float32(x):
    """Floating tensors (also inside lists/tuples/dicts) cast to float32; everything else as is."""
    if isinstance(x, torch.Tensor):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, (list, tuple)):
        return type(x)(_to_float32(y) for y in x)
    if isinstance(x, dict):
        return {k: _to_float32(v) for k, v in x.items()}
    return x


def load_stream_frames(stream_dir: str) -> list[tuple[str, object]]:
    """Decode every *.jpg in stream_dir (sorted by name) once: [(path, uint8 HWC RGB), ...].

    Decoding happens at load time so file I/O is never inside the measured loop."""
    if not os.path.isdir(stream_dir):
        raise ValueError(f"--stream-dir {stream_dir!r} is not a directory")
    paths = sorted(os.path.join(stream_dir, n) for n in os.listdir(stream_dir)
                   if n.lower().endswith(".jpg"))
    if not paths:
        raise ValueError(f"--stream-dir {stream_dir!r} has no *.jpg images")
    return [(p, read_rgb(p)) for p in paths]


# --------------------------------------------------------------------------
# Image task (classification + detection)
# --------------------------------------------------------------------------
class ImageTask(TaskAdapter):
    name = "image"

    def __init__(self):
        self._module = None
        self._is_detection = False
        self._imgsz = 640
        self._conf = 0.25
        self._check_image = None
        self._checked = False
        self._live = False
        self._cam = None
        self._frame_iter = None
        self._frame = None          # fixed uint8 HWC RGB source frame (non-live, repeat)
        self._model_name = ""
        self._batch = 1
        self._input_image = None    # --input-image (model input); None = the check image
        self._stream = None         # [(path, frame)] when --frames-source stream
        self._k = 0                 # stream cursor
        self._half = False          # --quant fp16: float16 module and input, float32 NMS
        self._tv = False            # torchvision classifier (handles --quant itself)
        self._variant_oracle = False  # non-fp32 / pruned: the oracle must test the EXECUTED module
        # what run.py records in run_meta (see yolo_variants.py); quantized_modules is None
        # unless an int8 variant was loaded
        self.variant = {"quant": "fp32", "prune": None, "prune_ratio": None,
                        "quant_weights_sha256": None, "quantized_modules": None,
                        "dynamic_skipped": []}

    def load(self, model: str, opt):
        self._model_name = model
        self._imgsz = opt.imgsz
        self._conf = opt.conf
        self._check_image = opt.check_image
        self._live = getattr(opt, "live_camera", False)
        self._batch = getattr(opt, "batch", None) or 1
        self._input_image = getattr(opt, "input_image", None)
        if getattr(opt, "frames_source", "repeat") == "stream":
            self._stream = load_stream_frames(getattr(opt, "stream_dir", "inputs/stream50"))
        # torchvision models (e.g. torchvision:efficientnet_b0)
        if model.startswith(("torchvision:", "tv:")):
            self._tv = True
            self._module = self._load_torchvision(model.split(":", 1)[1], opt)
            self._is_detection = False
        # ultralytics detection (yolo11n.pt / yolov8n.pt / .model)
        elif model.endswith(".pt") or model.startswith(("yolo", "yolov")):
            import ultralytics  # noqa: WPS433
            yolo = ultralytics.YOLO(model)
            self._module = yolo.model            # the DetectionModel nn.Module
            self._is_detection = True
            self._yolo = yolo
            self._apply_variant(model, opt)
        else:
            # generic classification / any nn.Module weights
            from torch.serialization import add_safe_globals  # not needed
            sd = torch.load(model, map_location="cpu")
            self._module = sd.get("model", sd) if isinstance(sd, dict) else sd
            if not isinstance(self._module, nn.Module):
                raise TypeError(f"{model} did not load to an nn.Module")
            self._module.eval()
        if not self._is_detection and (getattr(opt, "prune", None)
                                       or (getattr(opt, "quant", "fp32") != "fp32" and not self._tv)):
            raise ValueError("--quant / --prune are only supported for ultralytics YOLO models "
                             "(--quant also for torchvision models)")
        return self

    def _load_torchvision(self, m_name: str, opt) -> nn.Module:
        """torchvision classifier, weights=None (offline), at opt.imgsz and --quant variant.

        ViT/MaxViT bake the input size into the model (position embeddings / partition grids), so
        it is passed at construction. int8-static uses torchvision.models.quantization, whose
        quantize=True fuses and calibrates on its own random input (eager torch.ao, qnnpack):
        no weights file. int8-dynamic only touches Linear (ViT/Swin); 0 modules is an error."""
        import re
        import torchvision.models as tvm
        import yolo_variants as yv
        if not hasattr(tvm, m_name):
            raise ValueError(f"unknown torchvision model: {m_name}")
        quant = getattr(opt, "quant", "fp32") or "fp32"
        if quant not in yv.QUANT_CHOICES:
            raise ValueError(f"unknown --quant {quant!r}; valid: {list(yv.QUANT_CHOICES)}")
        if quant == "bf16":
            raise ValueError("--quant bf16 is only supported with --task lm")
        if getattr(opt, "quant_weights", None):
            raise ValueError("--quant-weights is only used for YOLO models: torchvision int8-static "
                             "calibrates itself (weights=None)")
        S = opt.imgsz
        kw = {}
        if m_name.startswith("vit_"):
            patch = int(re.search(r"_(\d+)$", m_name).group(1))
            if S % patch:
                raise ValueError(f"{m_name}: --imgsz {S} must be divisible by the patch size {patch}")
            kw["image_size"] = S
        elif m_name == "maxvit_t":
            if S % 32:
                raise ValueError(f"{m_name}: --imgsz {S} must be divisible by 32")
            kw["input_size"] = (S, S)   # partition size handled below (maxvit_t hard-codes 7)
        elif m_name.startswith("swin_") and S % 32:
            raise ValueError(f"{m_name}: --imgsz {S} must be divisible by 32")
        self.variant["quant"] = quant
        if quant == "int8-static":
            import torch
            import torchvision.models.quantization as tvq
            if not hasattr(tvq, m_name) or not callable(getattr(tvq, m_name)) \
                    or m_name.startswith(("quantize", "Quantizable")):
                have = sorted(n for n in dir(tvq) if n[0].islower() and callable(getattr(tvq, n))
                              and not n.startswith(("quantize", "_")) and hasattr(getattr(tvq, n), "__wrapped__"))
                raise ValueError(f"--quant int8-static is not supported for torchvision {m_name}; "
                                 f"supported models: {', '.join(have)}")
            torch.backends.quantized.engine = "qnnpack"
            m = getattr(tvq, m_name)(weights=None, quantize=True, backend="qnnpack", **kw).eval()
            self.variant["quantized_modules"] = yv.count_quantized_modules(m)
            if not self.variant["quantized_modules"]:
                raise ValueError(f"torchvision {m_name} int8-static quantized 0 modules")
        else:
            if m_name == "maxvit_t":
                # maxvit_t hard-codes partition_size=7, valid only for multiples of 224. Rebuild its
                # recipe with partition = S/32 (the last-stage grid; = 7 at 224, so identical there).
                from torchvision.models.maxvit import _maxvit
                m = _maxvit(stem_channels=64, block_channels=[64, 128, 256, 512],
                            block_layers=[2, 2, 5, 2], head_dim=32, stochastic_depth_prob=0.2,
                            partition_size=S // 32, weights=None, **kw).eval()
            else:
                m = getattr(tvm, m_name)(weights=None, **kw).eval()
            if quant == "int8-dynamic":
                m, n, self.variant["dynamic_skipped"] = yv.quantize_dynamic_counted(m)
                if not n:
                    raise ValueError(f"--quant int8-dynamic quantized 0 modules in torchvision {m_name}: "
                                     "it only replaces Linear layers (use ViT/Swin)")
                m.eval()
                self.variant["quantized_modules"] = n
            elif quant == "fp16":
                m = m.half()
                self._half = True
        self._variant_oracle = quant != "fp32"
        return m

    def _apply_variant(self, model: str, opt) -> None:
        """--quant / --quant-weights / --prune: replace the module that is executed.

        fp32 (the default) changes nothing. The ultralytics YOLO object is kept only for the v1
        oracle; a variant is checked through the executed module (oracle)."""
        import yolo_variants as yv
        quant = getattr(opt, "quant", "fp32") or "fp32"
        prune = getattr(opt, "prune", None)
        qweights = getattr(opt, "quant_weights", None)
        if quant not in yv.QUANT_CHOICES:
            raise ValueError(f"unknown --quant {quant!r}; valid: {list(yv.QUANT_CHOICES)}")
        if quant == "bf16":
            raise ValueError("--quant bf16 is only supported with --task lm")
        if prune and quant != "fp32":
            raise ValueError("--prune cannot be combined with --quant other than fp32")
        if qweights and quant != "int8-static":
            raise ValueError("--quant-weights is only used with --quant int8-static")
        self.variant["quant"] = quant
        if prune:
            art = yv.load_artifact(prune, yv.PRUNED_FORMAT)
            self._check_base_model(art, model, prune)
            ratio = art.get("ratio")
            if not isinstance(ratio, (int, float)) or not 0.0 < ratio < 1.0:
                raise ValueError(f"{prune}: artifact 'ratio' must be a number in (0, 1), got {ratio!r}")
            self._module = art["model"].eval()
            self.variant["prune"] = {"path": prune, "ratio": float(ratio), "sha256": sha256_file(prune)}
            self.variant["prune_ratio"] = float(ratio)
        elif quant == "int8-static":
            import torch
            if not qweights:
                raise ValueError("--quant int8-static needs --quant-weights PATH")
            torch.backends.quantized.engine = "qnnpack"
            art = yv.load_artifact(qweights, yv.INT8S_FORMAT)
            self._check_base_model(art, model, qweights)
            self._module = art["model"].eval()   # replaces yolo.model for the forward
            self.variant["quant_weights_sha256"] = sha256_file(qweights)
            self.variant["quantized_modules"] = yv.count_quantized_modules(self._module)
            declared = art.get("quantized_compute_modules")
            if declared is not None and declared != self.variant["quantized_modules"]:
                raise ValueError(f"{qweights}: artifact declares {declared} quantized compute modules "
                                 f"but {self.variant['quantized_modules']} were loaded")
        elif quant == "int8-dynamic":
            (self._module, self.variant["quantized_modules"],
             self.variant["dynamic_skipped"]) = yv.quantize_dynamic_counted(self._module)
            self._module.eval()
        elif quant == "fp16":
            self._module = self._module.half()
            self._half = True
        self._variant_oracle = quant != "fp32" or bool(prune)

    @staticmethod
    def _check_base_model(art: dict, model: str, path: str) -> None:
        base = art.get("base_model")
        if base is not None and os.path.basename(base) != os.path.basename(model):
            raise ValueError(f"{path}: artifact was made from base_model {base!r}, "
                             f"but --model is {model!r}")

    @property
    def module(self) -> nn.Module:
        return self._module

    def modes(self) -> list[str]:
        return ["forward"]

    def _source_frame(self):
        """uint8 HWC RGB frame: --input-image if given (must be readable), else the check
        image, else a fixed synthetic 640x480."""
        if self._frame is None:
            import numpy as np
            img = None
            if self._input_image:
                img = read_rgb(self._input_image)
            elif self._check_image:
                import cv2
                bgr = cv2.imread(self._check_image)
                if bgr is not None:
                    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if img is None:
                img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
            self._frame = np.ascontiguousarray(img)
        return self._frame

    def preprocess(self, frame):
        """uint8 HWC RGB -> float 1x3xSxS. Detection: letterbox (pad 114) to imgsz, /255.
        Classification: resize to imgsz, ImageNet mean/std normalization."""
        import cv2
        import numpy as np
        S = self._imgsz
        if self._is_detection:
            h, w = frame.shape[:2]
            r = min(S / h, S / w)
            nh, nw = int(round(h * r)), int(round(w * r))
            canvas = np.full((S, S, 3), 114, dtype=np.uint8)
            top, left = (S - nh) // 2, (S - nw) // 2
            canvas[top:top + nh, left:left + nw] = cv2.resize(frame, (nw, nh),
                                                              interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(canvas).permute(2, 0, 1).contiguous().float() / 255.0
            return (t.half() if self._half else t).unsqueeze(0)
        else:
            img = cv2.resize(frame, (S, S), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            t = (t - mean) / std
            if self._half:
                t = t.half()
        return t.unsqueeze(0)

    def input_identity(self) -> dict:
        """What was fed to the model, for run_meta["inputs"]: source + file paths and sha256."""
        if self._live:
            return {"source": "camera", "files": []}
        if self._stream is not None:
            paths = [p for p, _ in self._stream]
            return {"source": "stream",
                    "files": [{"path": p, "sha256": sha256_file(p)} for p in paths]}
        path = self._input_image or self._check_image
        files = ([{"path": path, "sha256": sha256_file(path)}]
                 if path and os.path.isfile(path) else [])
        return {"source": "repeat", "files": files}

    def _batch_input(self):
        """Bx3xSxS model input. Repeat: B copies of the one preprocessed frame. Stream: B
        consecutive stream images (cycling). Camera: B fresh captures."""
        B = self._batch
        if self._live:
            with self.step("camera_capture"):
                frames = [self._camera_frame() for _ in range(B)]
            with self.step("preprocess"):
                return torch.cat([self.preprocess(f) for f in frames], dim=0)
        with self.step("preprocess"):
            if self._stream is not None:
                n = len(self._stream)
                xs = [self.preprocess(self._stream[(self._k + i) % n][1]) for i in range(B)]
                self._k = (self._k + B) % n
                return torch.cat(xs, dim=0)
            x = self.preprocess(self._source_frame())
            return x.repeat(B, 1, 1, 1) if B > 1 else x

    def postprocess(self, out):
        """Detection: NMS (conf 0.25, IoU 0.45). Classification: softmax + top-5."""
        if self._is_detection:
            from ultralytics.utils.nms import non_max_suppression
            if self._half:
                out = _to_float32(out)
            return non_max_suppression(out, conf_thres=self._conf, iou_thres=0.45)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        if logits.dtype == torch.float16:
            logits = logits.float()   # fp16 softmax on CPU is slow/unsupported on some builds
        return torch.softmax(logits, dim=-1).topk(min(5, logits.shape[-1]), dim=-1)

    def _camera_frame(self):
        """Next raw camera frame (HWC uint8 RGB888); starts the camera on first use."""
        if self._frame_iter is None:
            from cam import Camera
            self._cam = Camera(size=(640, 480))
            meta = self._cam.start()
            self._frame_iter = self._cam.frames()
            self.cam_meta = meta
        import numpy as np
        return np.ascontiguousarray(next(self._frame_iter))

    def run_one(self, mode: str):
        with torch.no_grad():
            x = self._batch_input()   # same preprocess for camera, fixed and stream frames
            with self.step("forward"):
                out = self._module(x)
            with self.step("postprocess"):
                self.postprocess(out)
            return out

    def stop_camera(self):
        if self._cam is not None:
            self._cam.stop()
            self._cam = None
            self._frame_iter = None

    def _executed_max_conf(self) -> float:
        """Max NMS confidence of the executed module on the check image (same preprocess ->
        forward -> NMS path as run_one, batch 1)."""
        with torch.no_grad():
            dets = self.postprocess(self._module(self.preprocess(read_rgb(self._check_image))))
        return max((float(d[:, 4].max()) for d in dets if len(d)), default=0.0)

    def oracle(self) -> bool:
        if self._is_detection and self._check_image and self._variant_oracle:
            # a variant's own forward: yolo.predict would test the untouched FP32 model
            r = self._executed_max_conf()
            self._checked = r
            return r >= self._conf
        if self._is_detection and self._check_image:
            from detector import Detector
            r = Detector.max_conf(self._yolo.predict(self._check_image,
                                                     imgsz=self._imgsz, verbose=False)[0])
            ok = r >= self._conf
            self._checked = r
            return ok
        # open-loop: a real forward that stays finite is the sanity check
        return finite_ok(self.run_one("forward"))


# --------------------------------------------------------------------------
# MiniGPT — torch-only causal LM (verification vehicle; no transformers dep)
# Exercises: int64 Embedding input, LayerNorm, nn.MultiheadAttention (multi-
# tensor leaf), Linear head. Modes prefill (full seq) + decode (1 token).
# --------------------------------------------------------------------------
class _Block(nn.Module):
    def __init__(self, d, nhead):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, batch_first=True)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        h = self.norm1(x)
        a, _ = self.attn(h, h, h)      # causal, but kernels identical for power
        x = x + a
        x = x + self.norm2(x)
        return x


class MiniGPT(nn.Module):
    def __init__(self, d_model=64, nhead=4, nlayer=2, vocab=256):
        super().__init__()
        self.d = d_model
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Parameter(torch.zeros(1, 256, d_model))
        self.blocks = nn.ModuleList([_Block(d_model, nhead) for _ in range(nlayer)])
        self.head = nn.Linear(d_model, vocab)

    def forward(self, idx):            # idx: [B, T] int64
        T = idx.shape[1]
        x = self.tok(idx) * math.sqrt(self.d)
        x = x + self.pos[:, :T]
        for b in self.blocks:
            x = b(x)
        return self.head(x)


class MiniGPTExplicit(torch.nn.Module):
    def __init__(self, d_model=64, nhead=4, nlayer=2, vocab=256):
        super().__init__()
        import math
        self.d=d_model; self.nhead=nhead
        self.tok=torch.nn.Embedding(vocab,d_model)
        self.pos=torch.nn.Parameter(torch.zeros(1,256,d_model))
        self.qkv=torch.nn.ModuleList([torch.nn.Linear(d_model,3*d_model) for _ in range(nlayer)])
        self.proj=torch.nn.ModuleList([torch.nn.Linear(d_model,d_model) for _ in range(nlayer)])
        self.n1=torch.nn.ModuleList([torch.nn.LayerNorm(d_model) for _ in range(nlayer)])
        self.n2=torch.nn.ModuleList([torch.nn.LayerNorm(d_model) for _ in range(nlayer)])
        self.head=torch.nn.Linear(d_model,vocab)
    def forward(self, idx):
        import math, torch.nn.functional as F
        T=idx.shape[1]; x=self.tok(idx)*math.sqrt(self.d)+self.pos[:,:T]
        B,T,C=x.shape; H=self.nhead; Dh=C//H
        for qkv,proj,n1,n2 in zip(self.qkv,self.proj,self.n1,self.n2):
            h=n1(x); q,k,v=qkv(h).chunk(3,dim=-1)
            q=q.view(B,T,H,Dh).transpose(1,2); k=k.view(B,T,H,Dh).transpose(1,2); v=v.view(B,T,H,Dh).transpose(1,2)
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            a=a.transpose(1,2).reshape(B,T,C); x=x+proj(a); x=x+n2(x)
        return self.head(x)


HF_CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "hf_configs")
LM_QUANTS = ("fp32", "int8-dynamic", "bf16")   # --task lm precisions (fp16 / int8-static are image-only)
LM_SEED = 0


class TokenLMTask(TaskAdapter):
    """Causal LM: `prefill` = one forward over --seq fixed random token ids; `decode` = one token step.

    Models: `minigpt` / `minigpt-explicit` (built in, no cache: decode is a 1-token forward, as before),
    `hf-config:<name>` (data/hf_configs/<name>.json built with from_config: random weights, no download,
    the Pi has no internet) and `hf:<name>` (from_pretrained, needs the weights locally).

    HF decode is a real KV-cache step: the cache is filled once by a prefill over --seq tokens, each
    measured iteration feeds ONE token (greedy argmax of the previous step's logits, no EOS stop) with
    that cache, then crops the cache back to --seq, so every iteration sees the same context length
    (the power cell measures one steady decode step, not a context that grows over the cell). The
    oracle additionally runs a real uncropped --gen token generation and checks the cache grew to
    seq+gen. Caveat: the first decode call also pays the cache-filling prefill; run.py's warm-up and
    frame 0 keep it out of the latency stats, but it shows in the --op-profile op rows of decode mode.
    --quant int8-dynamic (nn.Linear, qnnpack) and bf16 (model.to(bfloat16)) apply to every LM.
    """
    name = "lm"

    def __init__(self):
        self._module = None
        self._seq = 64
        self._gen = 32
        self._vocab = 256
        self._mode = "prefill"
        self._hf = False
        self._ids = None            # fixed prompt (HF models)
        self._cache = None          # KV cache at length seq (HF decode)
        self._next = None           # token fed by the next decode step
        self.variant = {"quant": "fp32", "prune": None, "prune_ratio": None,
                        "quant_weights_sha256": None, "quantized_modules": None,
                        "dynamic_skipped": []}

    def load(self, model: str, opt):
        import json
        self._seq = opt.seq
        self._gen = getattr(opt, "gen", None) or 32
        quant = getattr(opt, "quant", "fp32") or "fp32"
        if quant not in LM_QUANTS:
            raise ValueError(f"--quant {quant!r} is not supported for --task lm; valid: {list(LM_QUANTS)}")
        if model == "minigpt":
            self._module = MiniGPT(vocab=self._vocab)
            self._vocab = 256
        elif model == "minigpt-explicit":
            self._module = MiniGPTExplicit()
            self._vocab = 256
        elif model.startswith("hf-config:"):
            import transformers  # noqa: WPS433
            d = getattr(opt, "hf_config_dir", None) or HF_CONFIG_DIR
            path = os.path.join(d, model[len("hf-config:"):] + ".json")
            if not os.path.isfile(path):
                raise ValueError(f"no HF config {path} (--model hf-config:<file stem in data/hf_configs>)")
            with open(path) as f:
                cfg = json.load(f)
            config = transformers.AutoConfig.for_model(cfg.pop("model_type"), **cfg)
            # dtype fp32 explicitly: the published configs say bfloat16; bf16 is --quant bf16's job
            self._module = transformers.AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
            self._hf = True
        elif model.startswith("hf:"):
            # transformers-backed causal LM from local weights (no download on the Pi)
            from transformers import AutoModelForCausalLM  # noqa: WPS433
            self._module = AutoModelForCausalLM.from_pretrained(
                model[3:], dtype="auto", low_cpu_mem_usage=True).eval()
            self._hf = True
        else:
            raise ValueError(f"unknown LM '{model}' (use 'minigpt', 'hf-config:<name>' or 'hf:<name>')")
        if self._hf:
            if self._seq <= 0:
                self._seq = 64
            self._vocab = self._module.config.vocab_size
            maxpos = getattr(self._module.config, "max_position_embeddings", None)
            if maxpos and self._seq + self._gen > maxpos:
                raise ValueError(f"--seq {self._seq} + --gen {self._gen} exceeds max_position_embeddings {maxpos}")
            g = torch.Generator().manual_seed(LM_SEED)
            self._ids = torch.randint(0, self._vocab, (1, self._seq), dtype=torch.int64, generator=g)
        self.variant["quant"] = quant
        if quant == "int8-dynamic":
            import yolo_variants as yv
            self._module, n, self.variant["dynamic_skipped"] = yv.quantize_dynamic_counted(self._module)
            self.variant["quantized_modules"] = n
            if not n:
                raise ValueError("--quant int8-dynamic quantized 0 modules in the LM")
        elif quant == "bf16":
            self._module = self._module.to(torch.bfloat16)
        return self

    @property
    def module(self) -> nn.Module:
        return self._module

    def modes(self) -> list[str]:
        return ["prefill", "decode"]

    @property
    def gen(self) -> int:
        return self._gen

    def prompt_ids(self) -> torch.Tensor:
        return self._ids

    def cache_len(self) -> int:
        return self._cache.get_seq_length() if self._cache is not None else 0

    def next_token(self) -> torch.Tensor:
        self._ensure_cache()
        return self._next

    @staticmethod
    def _greedy(out) -> torch.Tensor:
        return out.logits[:, -1:, :].argmax(dim=-1)

    def _ensure_cache(self) -> None:
        if self._cache is None:
            with torch.no_grad():
                out = self._module(self._ids, use_cache=True)
            self._cache = out.past_key_values
            self._next = self._greedy(out)

    # Cache restore. cache.crop() cannot undo a step on a sliding-window layer once the context has
    # reached the window (it raises: the layer dropped the oldest token). transformers 5.17 dynamic
    # layers never update in place (update() rebinds keys/values to a new torch.cat result), so holding
    # the old tensor references and the cumulative-length counter and putting them back is an exact
    # rollback for full, sliding and hybrid caches. It costs O(layers) pointer assignments, no copy.
    def _snapshot_cache(self) -> list[tuple]:
        return [(l, l.keys, l.values, getattr(l, "cumulative_length", None)) for l in self._cache.layers]

    def _restore_cache(self, snap: list[tuple]) -> None:
        for l, k, v, cum in snap:
            l.keys, l.values = k, v
            if cum is not None:
                l.cumulative_length = cum

    def generate(self) -> torch.Tensor:
        """--gen greedy new tokens from the prompt, no EOS stop, own cache (uncropped: it grows to seq+gen)."""
        with torch.no_grad():
            out = self._module(self._ids, use_cache=True)
            cache, toks = out.past_key_values, []
            for _ in range(self._gen):
                tok = self._greedy(out)
                toks.append(tok)
                out = self._module(tok, past_key_values=cache, use_cache=True)
            if cache.get_seq_length() != self._seq + self._gen:
                raise RuntimeError(f"KV cache length {cache.get_seq_length()} != seq+gen {self._seq + self._gen}")
        return torch.cat(toks, dim=1)

    def generate_request(self, prompt_tokens: int, new_tokens: int) -> tuple[float, float]:
        """One mission `generate` request (R7 Phase 7): a prefill over the first `prompt_tokens` fixed prompt ids inside a
        `prefill` step, then `new_tokens` greedy one-token steps (no EOS stop, own cache, never cropped) inside a `decode` step.
        Returns (prefill_ms, decode_ms_per_token). It never touches the measured-mode cache (self._cache / self._next), so the
        mission's request is independent of the lifecycle calls. HF models only: minigpt has no KV cache."""
        if not self._hf:
            raise RuntimeError("generate_request needs an HF model (hf-config: / hf:); minigpt has no KV cache")
        P, N = int(prompt_tokens), int(new_tokens)
        if not 1 <= P <= self._seq:
            raise ValueError(f"prompt_tokens {P} must be in 1..--seq ({self._seq})")
        if N < 1:
            raise ValueError(f"new_tokens must be >= 1, got {N}")
        maxpos = getattr(self._module.config, "max_position_embeddings", None)
        if maxpos and P + N > maxpos:
            raise ValueError(f"prompt_tokens {P} + new_tokens {N} exceeds max_position_embeddings {maxpos}")
        with torch.no_grad():
            t0 = time.perf_counter()
            with self.step("prefill"):
                out = self._module(self._ids[:, :P], use_cache=True)
            prefill_ms = (time.perf_counter() - t0) * 1000.0
            cache = out.past_key_values
            t0 = time.perf_counter()
            with self.step("decode"):
                for _ in range(N):
                    out = self._module(self._greedy(out), past_key_values=cache, use_cache=True)
            decode_ms = (time.perf_counter() - t0) * 1000.0
            if cache.get_seq_length() != P + N:
                raise RuntimeError(f"KV cache length {cache.get_seq_length()} != prompt_tokens+new_tokens {P + N}")
        return prefill_ms, decode_ms / N

    def _run_hf(self, mode: str):
        with torch.no_grad():
            if mode == "prefill":
                with self.step("preprocess"):
                    idx = self._ids
                with self.step("forward"):
                    out = self._module(idx, use_cache=True)
                with self.step("postprocess"):
                    torch.softmax(out.logits[:, -1, :].float(), dim=-1).argmax(dim=-1)
                return out
            self._ensure_cache()         # the first decode call also pays the cache-filling prefill
            with self.step("preprocess"):
                idx = self._next
                snap = self._snapshot_cache()
            with self.step("forward"):
                out = self._module(idx, past_key_values=self._cache, use_cache=True)
            with self.step("postprocess"):
                self._next = self._greedy(out)
                self._restore_cache(snap)   # same context (seq) for every iteration, any cache layer type
            return out

    def run_one(self, mode: str):
        if self._hf:
            return self._run_hf(mode)
        T = self._seq if mode == "prefill" else 1
        with torch.no_grad():
            with self.step("preprocess"):
                idx = torch.randint(0, self._vocab, (1, T), dtype=torch.int64)
            with self.step("forward"):
                out = self._module(idx)
            with self.step("postprocess"):
                logits = out.logits if hasattr(out, "logits") else out
                torch.softmax(logits[:, -1, :].float(), dim=-1).argmax(dim=-1)
            return out

    def oracle(self) -> bool:
        # an HF ModelOutput is a dict, which finite_ok does not walk: check its logits
        lg = lambda o: getattr(o, "logits", o)  # noqa: E731
        ok_pre = finite_ok(lg(self.run_one("prefill")))
        ok_dec = finite_ok(lg(self.run_one("decode")))
        if self._hf:
            self.generate()              # raises if the cache length is wrong
        return ok_pre and ok_dec


# --------------------------------------------------------------------------
# Training — one optimizer step per iteration, every sub-phase stepped
# --------------------------------------------------------------------------
TRAIN_STEPS = ("dataload", "zero_grad", "forward", "loss", "backward", "optimizer_step")


class TrainTask(TaskAdapter):
    """Synthetic-data training: torchvision classifiers on images, MiniGPT-explicit on tokens.

    dataload draws a batch from a fixed uint8 pool (random flip + normalize for images), so the
    model can memorize it and the loss is meaningful. zero_grad uses set_to_none=False (a real
    memset). Steps per iteration: dataload, zero_grad, forward, loss, backward, optimizer_step.
    """
    name = "train"
    POOL_BATCHES = 4
    N_CLASSES = 10

    def __init__(self):
        self._module = None
        self._opt = None
        self._is_lm = False
        self._batch = 8
        self._imgsz = 128
        self._seq = 64
        self._vocab = 256
        self._pool_x = None
        self._pool_y = None
        self._k = 0
        self.losses: list[float] = []

    def load(self, model: str, opt):
        b = getattr(opt, "batch", None)
        self._batch = 8 if b is None else b
        self._imgsz = opt.imgsz
        self._seq = opt.seq
        if self._batch < 2:
            raise ValueError("--task train needs --batch >= 2 (BatchNorm in train mode)")
        g = torch.Generator().manual_seed(0)
        if model.startswith(("torchvision:", "tv:")):
            import torchvision.models as tvm
            m_name = model.split(":", 1)[1]
            if not hasattr(tvm, m_name):
                raise ValueError(f"unknown torchvision model: {m_name}")
            self._module = getattr(tvm, m_name)(weights=None, num_classes=self.N_CLASSES)
            n = self.POOL_BATCHES * self._batch
            self._pool_x = torch.randint(0, 256, (n, 3, self._imgsz, self._imgsz),
                                         dtype=torch.uint8, generator=g)
            self._pool_y = torch.randint(0, self.N_CLASSES, (n,), generator=g)
        elif model == "minigpt-explicit":
            self._module = MiniGPTExplicit(vocab=self._vocab)
            self._is_lm = True
            n = self.POOL_BATCHES * self._batch
            self._pool_x = torch.randint(0, self._vocab, (n, self._seq + 1), generator=g)
        else:
            raise ValueError(f"unknown train model '{model}' "
                             "(torchvision:<name> or minigpt-explicit)")
        self._module.train()
        name = getattr(opt, "optimizer", "sgd")
        params = self._module.parameters()
        if name == "sgd":
            self._opt = torch.optim.SGD(params, lr=0.01, momentum=0.9)
        elif name == "adam":
            self._opt = torch.optim.Adam(params, lr=1e-3)
        else:
            raise ValueError(f"unknown --optimizer '{name}' (sgd | adam)")
        self._mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return self

    @property
    def module(self) -> nn.Module:
        return self._module

    def modes(self) -> list[str]:
        return ["train"]

    def _dataload(self):
        b = self._batch
        i = (self._k % self.POOL_BATCHES) * b
        self._k += 1
        if self._is_lm:
            ids = self._pool_x[i:i + b]
            return ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        x = self._pool_x[i:i + b].float().div_(255.0)
        flip = torch.rand(b) < 0.5
        x[flip] = x[flip].flip(-1)
        return (x - self._mean) / self._std, self._pool_y[i:i + b]

    def run_one(self, mode: str):
        import torch.nn.functional as F
        with self.step("dataload"):
            x, y = self._dataload()
        with self.step("zero_grad"):
            self._opt.zero_grad(set_to_none=False)
        with self.step("forward"):
            out = self._module(x)
        with self.step("loss"):
            if self._is_lm:
                loss = F.cross_entropy(out.reshape(-1, out.shape[-1]), y.reshape(-1))
            else:
                loss = F.cross_entropy(out, y)
        with self.step("backward"):
            loss.backward()
        with self.step("optimizer_step"):
            self._opt.step()
        v = float(loss.detach())
        self.losses.append(v)
        return loss.detach()

    def oracle(self) -> bool:
        return bool(self.losses) and all(math.isfinite(v) for v in self.losses)


_REGISTRY = {"image": ImageTask, "lm": TokenLMTask, "train": TrainTask}


def make_task(name: str, model: str, opt) -> TaskAdapter:
    if name not in _REGISTRY:
        raise SystemExit(f"unknown --task '{name}'; valid: {sorted(_REGISTRY)}")
    return _REGISTRY[name]().load(model, opt)