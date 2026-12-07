"""Mezcla fotos completas y recortes manteniendo el número de pasos por época."""

import random

import torch

from src.dataset import FruitDataset


class MixedCropDataset(FruitDataset):
    """Alterna qué mitad de las imágenes se recorta en cada época."""

    def __init__(self, *args, seed, **kwargs):
        super().__init__(*args, **kwargs)
        self.seed = seed
        order = list(range(len(self)))
        random.Random(seed).shuffle(order)
        self.first_half = set(order[:len(order) // 2])
        self.epoch = 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        if (index in self.first_half) != (self.epoch % 2 == 1):
            return image, target

        height, width = image.shape[-2:]
        crop_width = max(1, round(width * 0.55))
        crop_height = max(1, round(height * (544 / 960)))
        # Recorre los cuatro recortes en sucesivas épocas de recorte.
        tile = (self.epoch // 2 + index + self.seed) % 4
        left = (width - crop_width) * (tile % 2)
        top = (height - crop_height) * (tile // 2)
        return crop_example(image, target, left, top, crop_width, crop_height)


def crop_example(image, target, left, top, width, height):
    cropped = image[:, top:top + height, left:left + width].contiguous()
    masks = target["masks"][:, top:top + height, left:left + width]

    boxes = []
    keep = []
    for index, mask in enumerate(masks):
        rows, cols = torch.where(mask)
        if rows.numel():
            keep.append(index)
            boxes.append([cols.min().item(), rows.min().item(),
                          cols.max().item() + 1, rows.max().item() + 1])

    keep = torch.tensor(keep, dtype=torch.long)
    return cropped, {
        **target,
        "boxes": target["boxes"].new_tensor(boxes).reshape(-1, 4),
        "masks": masks[keep].contiguous(),
        "labels": target["labels"][keep],
    }

