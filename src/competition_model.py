"""Modelo de experimentos: configuración explícita al entrenar y al cargar."""

import torch.nn as nn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FrozenBatchNorm2d

from src.model import create_model


def frozen_norms(module):
    # COCO V1 usa FrozenBatchNorm con eps=0. Conservamos la misma capa al recargar.
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            module.add_module(name, FrozenBatchNorm2d(child.num_features, eps=0.0))
        else:
            frozen_norms(child)


def build(config, *, pretrained=False, training=False):
    model = create_model(pretrained=pretrained, min_size=960, small_anchors=True)
    if not pretrained and config.get("normalization") == "frozen_bn_coco_v1":
        frozen_norms(model.backbone)
    if config.get("normalization") == "frozen_bn_coco_v1":
        # COCO deja entrenables layer2–4. Reanudar conserva ese mismo conjunto.
        for name, parameter in model.backbone.body.named_parameters():
            parameter.requires_grad_(name.startswith(("layer2.", "layer3.", "layer4.")))
    if config.get("anchor_min", 16) != 16:
        size = config["anchor_min"]
        model.rpn.anchor_generator = AnchorGenerator(
            sizes=tuple((size * 2**level,) for level in range(5)),
            aspect_ratios=((0.5, 1.0, 2.0),) * 5,
        )
    model.transform.min_size = tuple(config.get("train_min_sizes", [960])) if training else (960,)
    model.transform.max_size = config.get("train_max_size", 1333) if training else 1333
    return model
