"""Train the multi-part text-to-3D conditional VAE (data generated on the fly)."""
import argparse
import json
import time

import numpy as np
import torch

import dataset
from model import VAE, loss_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out", default="model.pt")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--beta", type=float, default=None,
                    help="KL fixe (sinon montée progressive vers 0.001)")
    ap.add_argument("--neg-weight", type=float, default=1.0,
                    help="surpondération des voxels négatifs (anti-bavures)")
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(1)
    pos_weight = torch.tensor(dataset.part_pos_weights()).view(1, -1, 1, 1, 1)
    print(f"training on-the-fly, parts={len(dataset.PARTS)}, vocab={len(dataset.VOCAB)}")

    model = VAE(len(dataset.VOCAB))
    if args.resume:
        ckpt = torch.load(args.out, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"Resumed from {args.out}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    beta = args.beta if args.beta is not None else 0.0
    ramp = 0.001 if args.beta is None else args.beta
    t0 = time.time()
    for step in range(1, args.steps + 1):
        if args.beta is None:
            beta = min(ramp, beta + ramp / (args.steps * 0.4))
        prompts, vox, mask, class_ids = dataset.build_batch(args.batch, rng)
        vox = torch.from_numpy(vox)
        mask = torch.from_numpy(mask)
        cls_t = torch.from_numpy(class_ids)
        recon, mu, logvar = model(vox, mask, cls_t)
        loss, bce, kld = loss_fn(recon, vox, mu, logvar, pos_weight,
                                 beta=beta, neg_weight=args.neg_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            with torch.no_grad():
                pred = (torch.sigmoid(recon) > 0.5).float()
                inter = (pred * vox).sum()
                union = ((pred + vox).clamp(0, 1)).sum()
                iou = (inter / union.clamp(min=1)).item()
            print(f"step {step:5d}  loss {loss.item():.4f}  bce {bce:.4f}  "
                  f"kld {kld:.3f}  IoU {iou:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    torch.save({"state_dict": model.state_dict(),
                "vocab": dataset.VOCAB, "parts": dataset.PARTS,
                "grid": dataset.GRID, "latent": model.latent, "cond": 64}, args.out)
    with open(args.out + ".meta.json", "w") as f:
        json.dump({"steps": args.steps, "batch": args.batch,
                   "parts": dataset.PARTS, "classes": dataset.CLASSES,
                   "final_iou": iou}, f, indent=2)
    print(f"Saved {args.out}  (final IoU {iou:.3f})")


if __name__ == "__main__":
    main()
