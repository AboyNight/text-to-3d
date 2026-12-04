"""Evaluate per-part generation quality: IoU between generated parts and
ground-truth parts of the prompted class."""
import numpy as np
import torch

import dataset
from generate import load_model

rng = np.random.default_rng(7)


def iou(a, b):
    a = a > 0.45
    b = b > 0.5
    inter = (a & b).sum()
    union = (a | b).sum()
    return inter / max(1, union)


def main():
    model = load_model()
    per_class = {}
    for cls in dataset.CLASSES:
        part_scores = {}
        for _ in range(4):
            p, scale, wide = dataset.sample_prompt_params(cls, rng)
            gt, _ = dataset.build_shape_array(cls, rng, scale, wide)
            with torch.no_grad():
                occ = model.generate(p, scale=0.4)
            for name in dataset.CLASS_PARTS[cls]:
                i = dataset.PART_INDEX[name]
                part_scores.setdefault(name, []).append(iou(occ[i].numpy(), gt[i]))
        means = {k: float(np.mean(v)) for k, v in part_scores.items()}
        per_class[cls] = means
        detail = "  ".join(f"{k}={v:.2f}" for k, v in means.items())
        print(f"{cls:8s} {detail}")
    flat = [v for parts in per_class.values() for v in parts.values()]
    print(f"\nmean part IoU: {np.mean(flat):.3f}")


if __name__ == "__main__":
    main()
