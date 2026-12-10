"""R7 Task 9: torchvision classifiers at a chosen input size, int8 (static/dynamic) and fp16."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import tasks  # noqa: E402


def _opt(imgsz=224, quant="fp32", **kw):
    d = dict(imgsz=imgsz, conf=0.25, check_image=None, batch=1, input_image=None,
             frames_source="repeat", quant=quant, prune=None, quant_weights=None, live_camera=False)
    d.update(kw)
    return SimpleNamespace(**d)


def _load(model, **kw):
    t = tasks.ImageTask()
    t.load(model, _opt(**kw))
    return t


def test_vit_b_16_input_size():
    t = _load("torchvision:vit_b_16", imgsz=256)
    with torch.no_grad():
        out = t.module(torch.zeros(1, 3, 256, 256))
    assert out.shape == (1, 1000)


def test_vit_size_not_divisible_by_patch():
    with pytest.raises(ValueError, match="divisible by the patch size 16"):
        _load("torchvision:vit_b_16", imgsz=250)


def test_maxvit_at_256():
    t = _load("torchvision:maxvit_t", imgsz=256)
    with torch.no_grad():
        out = t.module(torch.zeros(1, 3, 256, 256))
    assert out.shape == (1, 1000)


def test_swin_size_check():
    with pytest.raises(ValueError, match="divisible by 32"):
        _load("torchvision:swin_t", imgsz=250)


def test_int8_static_resnet18():
    t = _load("torchvision:resnet18", quant="int8-static")
    assert t.variant["quant"] == "int8-static"
    assert t.variant["quantized_modules"] > 0
    with torch.no_grad():
        assert t.module(torch.zeros(1, 3, 224, 224)).shape == (1, 1000)


def test_int8_static_unsupported_model():
    with pytest.raises(ValueError, match="supported") as e:
        _load("torchvision:vit_b_16", quant="int8-static")
    assert "resnet18" in str(e.value)


def test_int8_dynamic_vit_b_32():
    t = _load("torchvision:vit_b_32", imgsz=64, quant="int8-dynamic")
    assert t.variant["quantized_modules"] > 0
    with torch.no_grad():
        assert t.module(torch.zeros(1, 3, 64, 64)).shape == (1, 1000)


def test_int8_dynamic_zero_modules_refused():
    with pytest.raises(ValueError, match="0 modules"):
        _load("torchvision:squeezenet1_0", quant="int8-dynamic")


def test_fp16_resnet18():
    t = _load("torchvision:resnet18", quant="fp16")
    x = t.preprocess(t._source_frame())
    assert x.dtype == torch.float16
    with torch.no_grad():
        assert t.module(x).dtype == torch.float16
    assert t.variant["quant"] == "fp16"
    t.run_one("forward")   # postprocess on float16 logits must not raise


def test_prune_still_yolo_only():
    with pytest.raises(ValueError, match="only supported for ultralytics"):
        _load("torchvision:resnet18", prune="x.pt")


# ---- run.py argparse guard: --quant-weights only for YOLO -----------------------------------
def test_run_guard_quant_weights_yolo_only(capsys):
    import run
    a = run.parse_args(["--model", "torchvision:resnet18", "--quant", "int8-static"])
    assert a.quant == "int8-static" and a.quant_weights is None   # no weights file needed
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "torchvision:resnet18", "--quant", "int8-static",
                        "--quant-weights", "w.pt"])
    assert "only used for YOLO" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "yolo11n.pt", "--quant", "int8-static"])
    assert "needs --quant-weights" in capsys.readouterr().err
