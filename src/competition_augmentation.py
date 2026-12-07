"""Transformaciones conjuntas de imagen y máscaras para las ablaciones."""

import random

import torch
from torchvision.transforms import functional as TF

from src.dataset import FruitDataset


def rebuild_target(target, masks, labels):
    boxes, keep = [], []
    for index, mask in enumerate(masks):
        rows, columns = torch.where(mask)
        if rows.numel():
            keep.append(index)
            boxes.append([columns.min(), rows.min(), columns.max() + 1, rows.max() + 1])
    return {
        **target, "masks": masks[keep].contiguous(), "labels": labels[keep],
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
    }


def flip(image, target):
    return image.flip(-1), rebuild_target(target, target["masks"].flip(-1), target["labels"])


def paste_instance(image, target, donor_image, donor_target, instance, left, top):
    """Pega todas las partes de una instancia y resta su oclusión de las demás."""
    source = donor_target["masks"][instance].bool()
    rows, columns = torch.where(source)
    if not rows.numel():
        return image, target
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    x0, x1 = int(columns.min()), int(columns.max()) + 1
    height, width = image.shape[-2:]
    patch_mask = source[y0:y1, x0:x1]
    h, w = patch_mask.shape
    if left < 0 or top < 0 or left + w > width or top + h > height:
        raise ValueError("La fruta pegada debe caber dentro de la foto")
    pasted_mask = torch.zeros((height, width), dtype=torch.bool)
    pasted_mask[top:top+h, left:left+w] = patch_mask
    result = image.clone()
    patch = result[:, top:top+h, left:left+w]
    patch[:, patch_mask] = donor_image[:, y0:y1, x0:x1][:, patch_mask]
    old_masks = target["masks"] * (~pasted_mask).to(target["masks"].dtype)
    masks = torch.cat((old_masks, pasted_mask[None].to(old_masks.dtype)))
    labels = torch.cat((target["labels"], donor_target["labels"][instance:instance+1]))
    return result, rebuild_target(target, masks, labels)


class AugmentedFruitDataset(FruitDataset):
    def __init__(self, *args, copy_paste=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.copy_paste = copy_paste

    def __getitem__(self, index):
        image, target = super().__getitem__(index)
        if self.copy_paste and random.random() < 0.5:
            # El donante se elige exclusivamente de self.image_ids (entrenamiento).
            donor, donor_target = super().__getitem__(random.randrange(len(self)))
            eligible = torch.where(donor_target["masks"].flatten(1).sum(1) >= 20)[0].tolist()
            if eligible:
                instance = random.choice(eligible)
                rows, cols = torch.where(donor_target["masks"][instance])
                h, w = int(rows.max()-rows.min()+1), int(cols.max()-cols.min()+1)
                height, width = image.shape[-2:]
                if h <= height and w <= width:
                    image, target = paste_instance(
                        image, target, donor, donor_target, instance,
                        random.randint(0, width-w), random.randint(0, height-h),
                    )
        if random.random() < 0.5:
            image, target = flip(image, target)
        image = TF.adjust_brightness(image, random.uniform(0.85, 1.15))
        image = TF.adjust_contrast(image, random.uniform(0.85, 1.15))
        image = TF.adjust_saturation(image, random.uniform(0.9, 1.1))
        return image.clamp(0, 1), target
