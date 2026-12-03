"""M4: data.precision_of keeps bf16 apart from fp32."""
import data


def test_precision_of_bf16_is_its_own_label():
    assert data.precision_of("bf16", "bfloat16") == "bf16" and data.precision_of(None, "bfloat16") == "bf16"
    assert data.precision_of("fp32", "float32") == "fp32" and data.precision_of(None, None) == "fp32"
    assert data.precision_of("int8-static", None) == "int8" and data.precision_of("fp16", "float16") == "fp16"
