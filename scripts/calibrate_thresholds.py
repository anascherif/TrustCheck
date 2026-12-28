#!/usr/bin/env python
"""
Fit the reconstruction-test thresholds on labelled images.

    python scripts/calibrate_thresholds.py --real data/real --ai data/ai \
        [--vae-path /models/sd-vae-ft-mse] [--limit 500] [--out calibration.json]

For every image the autoencoder robust PSNR is measured exactly as in
production (same tiling and patch statistics), then a one-dimensional
logistic regression P(AI) = sigmoid((psnr - c) / s) is fitted by Newton's
method. The script prints AUC, accuracy at P = 0.5 and the environment
variables to set:

    TRUSTCHECK_VAE_PSNR_CENTER=<c>
    TRUSTCHECK_VAE_PSNR_SCALE=<s>

Use images that resemble production traffic (same JPEG quality range, same
generators) and keep a held-out set to check the numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def list_images(folder: str, limit: int):
    paths = []
    for base, _, files in os.walk(folder):
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in EXTS:
                paths.append(os.path.join(base, name))
    return sorted(paths)[:limit] if limit else sorted(paths)


def fit_logistic_1d(x: np.ndarray, y: np.ndarray, iters: int = 100):
    """Maximum-likelihood fit of P(y=1|x) = sigmoid(a + b x). Returns (a, b)."""
    X = np.stack([np.ones_like(x), x], axis=1)
    w = np.zeros(2)
    lam = 1e-6
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ w)))
        grad = X.T @ (p - y) + lam * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(2)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0]), float(w[1])


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC with tie correction."""
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    for v in np.unique(scores):
        m = scores == v
        ranks[m] = ranks[m].mean()
    pos = labels == 1
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True, help="folder of camera / authentic images")
    ap.add_argument("--ai", required=True, help="folder of AI-generated images")
    ap.add_argument("--vae-path", help="local diffusers AutoencoderKL directory (default: hub model id)")
    ap.add_argument("--limit", type=int, default=0, help="max images per class")
    ap.add_argument("--out", help="write the fitted values and per-image scores as JSON")
    args = ap.parse_args(argv)

    import latent_manifold_detector as lmd

    if args.vae_path:
        import torch
        from diffusers import AutoencoderKL

        lmd.set_vae_model(AutoencoderKL.from_pretrained(args.vae_path, torch_dtype=torch.float32))

    xs, ys, rows = [], [], []
    for label, folder in ((0, args.real), (1, args.ai)):
        for path in list_images(folder, args.limit):
            with open(path, "rb") as fh:
                res = lmd.analyze_with_vae(fh.read())
            psnr = res.get("robust_psnr_db")
            if psnr is None:
                print(f"skip {path}: {res.get('details')}", file=sys.stderr)
                continue
            xs.append(float(psnr))
            ys.append(label)
            rows.append(
                {
                    "path": path,
                    "label": label,
                    "robust_psnr_db": psnr,
                    "jpeg_quality": res.get("jpeg_quality"),
                }
            )

    x, y = np.asarray(xs), np.asarray(ys, dtype=float)
    if len(np.unique(y)) < 2:
        print("need usable images in both folders", file=sys.stderr)
        return 2

    a, b = fit_logistic_1d(x, y)
    if b <= 0:
        print(
            "warning: higher PSNR does not indicate AI on this data; the test does not "
            "separate these sets (check the autoencoder matches the generators)",
            file=sys.stderr,
        )
    center = -a / b if b != 0 else float(np.median(x))
    scale = 1.0 / abs(b) if b != 0 else 1.0
    p = 1.0 / (1.0 + np.exp(-(a + b * x)))
    acc = float(((p >= 0.5) == (y == 1)).mean())
    result = {
        "n_real": int((y == 0).sum()),
        "n_ai": int((y == 1).sum()),
        "psnr_center_db": round(center, 3),
        "psnr_scale_db": round(scale, 3),
        "auc": round(auc(x, y.astype(int)), 4),
        "accuracy_at_0.5": round(acc, 4),
        "real_median_psnr": round(float(np.median(x[y == 0])), 3),
        "ai_median_psnr": round(float(np.median(x[y == 1])), 3),
    }
    print(json.dumps(result, indent=2))
    print(f"\nTRUSTCHECK_VAE_PSNR_CENTER={center:.3f}\nTRUSTCHECK_VAE_PSNR_SCALE={scale:.3f}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({**result, "images": rows}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
