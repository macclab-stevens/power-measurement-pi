import flop_count as fc

R8_KEYS = {
    "resnet152": "resnet152",
    "wide_resnet101_2": "wresnet101",
    "mnasnet1_3": "mnasnet13",
    "vgg19": "vgg19",
    "swin_v2_b": "swinv2b",
    "vit_l_16": "vitl16",
}

OLD_SAMPLE = {
    "resnet18": "resnet18",
    "swin_t": "swint",
    "vit_b_16": "vitb16",
    "convnext_tiny": "convnextt",
    "resnet101": "resnet101",
    "regnet_y_1_6gf": "regnety16",
    "swin_v2_s": "swinv2s",
    "swin_b": "swinb",
    "vgg16": "vgg16",
    "inception_v3": "inceptionv3",
}


def test_r8_keys_added_and_old_keys_preserved():
    assert len(fc.KEYS) == 50
    for k, v in R8_KEYS.items():
        assert fc.KEYS[k] == v
    for k, v in OLD_SAMPLE.items():
        assert fc.KEYS[k] == v
