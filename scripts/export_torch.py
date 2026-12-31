#!/usr/bin/env python
"""Export a small, inference-only PyTorch model from a training checkpoint.

    python scripts/export_torch.py --ckpt runs/persian-vits-server-cpu/checkpoints/best.pt --out exports/torch

A training checkpoint also holds the discriminator and optimizer state (~10x the size).
model.pt keeps only what inference needs: the EMA generator weights, the config,
the symbol table and the speaker list. Load it the same way as a training checkpoint:

    from persian_tts.export.onnx_export import load_generator
    g, ck, audio_cfg = load_generator("exports/torch/model.pt")
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from persian_tts.export.onnx_export import load_generator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="exports/torch")
    a = ap.parse_args()

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    weights = ck["ema"] if "ema" in ck else ck["net_g"]  # stored as "ema": the key load_generator reads first
    slim = dict(ema=weights, config=ck["config"], symbols=ck["symbols"], speakers=ck["speakers"], step=ck.get("step"))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.pt"
    torch.save(slim, path)

    # Check: the slim model must produce exactly the same audio as the full checkpoint.
    g_full, ck_full, _ = load_generator(a.ckpt)
    g_slim, _, _ = load_generator(str(path))
    ids = torch.LongTensor([ck_full["encode"]("امروز هوا خیلی خوب است و ما به پارک می‌رویم.")])
    lengths = torch.LongTensor([ids.shape[1]])
    scales = torch.FloatTensor([0.0, 1.0, 0.8])  # noise off -> deterministic output
    sid = torch.LongTensor([0])
    with torch.no_grad():
        ref, _ = g_full.infer_onnx(ids, lengths, scales, sid)
        res, _ = g_slim.infer_onnx(ids, lengths, scales, sid)
    err = (ref - res).abs().max().item()
    print(f"torch check: samples={res.shape[-1]} max_abs_err={err:.2e}")
    assert err == 0.0, "slim model output differs from the checkpoint"

    size_mb = path.stat().st_size / 2**20
    print(f"saved {path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
