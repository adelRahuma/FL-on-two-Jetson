#!/usr/bin/env python3
"""Load the final global model and run it on fixed MNIST test images; record predictions and timing.

Run it on each Jetson (and on the PC for comparison) with the SAME model file and the SAME settings:
    python3 scripts/infer.py --model results/mnist-jetson/final_model.npz --run-id mnist-jetson --tag jetson-a

The sample images are chosen from the MNIST test set by --seed and --count (default: 10 images,
seed 0), so every machine uses exactly the same images. The model file's SHA-256 checksum is
recorded so you can show all machines loaded the identical model.

Timing:
  * per image: one image at a time, including the copy to the GPU and the result back to the CPU,
    with GPU synchronisation, after --warmup untimed runs (the first GPU calls are much slower)
  * batch: all sample images in one call, repeated --repeats times (median reported)

Output (results/<run-id>/inference/):
    inference_<tag>.csv     one row per image: index, true label, prediction, confidence, correct, time
    inference_<tag>.json    device, GPU, model checksum, timing summary, accuracy on the samples
    samples_<tag>.png       the sample images with true label and prediction (for the report)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pqfl.task_torch import TorchTask  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_grid(images, labels, preds, path):
    """Save the sample images in a row with 'true -> predicted' under each (needs Pillow)."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return False
    scale, pad, text_h = 3, 6, 16
    w = len(images) * (28 * scale + pad) + pad
    h = 28 * scale + 2 * pad + text_h
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (img, y, p) in enumerate(zip(images, labels, preds)):
        tile = Image.fromarray(img).resize((28 * scale, 28 * scale), Image.NEAREST).convert("RGB")
        x0 = pad + i * (28 * scale + pad)
        canvas.paste(tile, (x0, pad))
        draw.text((x0 + 4, pad + 28 * scale + 2), f"{y} -> {p}", fill=(0, 120, 0) if y == p else (200, 0, 0))
    canvas.save(path)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="final_model.npz saved by server.py")
    ap.add_argument("--data-dir", default="./data", help="where MNIST is stored/downloaded")
    ap.add_argument("--count", type=int, default=10, help="number of sample images")
    ap.add_argument("--seed", type=int, default=0, help="chooses which test images are used")
    ap.add_argument("--warmup", type=int, default=5, help="untimed runs before measuring")
    ap.add_argument("--repeats", type=int, default=20, help="repeats of the batch timing")
    ap.add_argument("--device", help="force 'cuda' or 'cpu' (default: GPU if available)")
    ap.add_argument("--tag", default=None, help="name for this machine in file names (default: hostname)")
    ap.add_argument("--run-id", default="inference", help="results/<run-id>/inference/ gets the output")
    args = ap.parse_args()

    task = TorchTask(data_dir=args.data_dir, device=args.device, load_train=False)
    info = task.describe()
    tag = args.tag or info["hostname"]
    out_dir = os.path.join("results", args.run_id, "inference")
    os.makedirs(out_dir, exist_ok=True)

    arrays = np.load(args.model)
    weights = [arrays[k] for k in sorted(arrays.files, key=lambda s: int(s.split("_")[-1]))]
    task.set_weights(weights)
    model_sha = sha256(args.model)

    n_test = len(task.test_set)
    indices = sorted(np.random.default_rng(args.seed).choice(n_test, size=min(args.count, n_test), replace=False).tolist())
    samples = [task.test_set[i] for i in indices]          # (normalised tensor, label)
    raw_images = [task.test_set.data[i].numpy() for i in indices]

    gpu = f" ({info['gpu_name']})" if info["gpu_name"] else ""
    print(f"[infer] device {info['device']}{gpu}, torch {info['torch_version']}, host {info['hostname']}")
    print(f"[infer] model {args.model} sha256 {model_sha[:16]}...; {len(indices)} test images, indices {indices}")

    # warm-up: the first GPU calls include one-off set-up (kernel loading, memory allocation)
    for _ in range(args.warmup):
        task.predict_one(samples[0][0])

    rows, times = [], []
    for idx, (x, y) in zip(indices, samples):
        pred, conf, ms = task.predict_one(x)
        times.append(ms)
        rows.append({"index": idx, "true_label": int(y), "predicted": pred, "confidence": round(conf, 6),
                     "correct": int(pred == int(y)), "time_ms": round(ms, 4)})
        print(f"[infer] image {idx:>5}: true {int(y)}  predicted {pred}  confidence {conf:.4f}  {ms:.3f} ms"
              + ("" if pred == int(y) else "   <-- wrong"))

    # batch timing: all sample images in one forward pass
    import torch
    batch = torch.stack([x for x, _ in samples])
    task.model.eval()
    batch_times = []
    with torch.no_grad():
        for _ in range(args.warmup):
            task.model(batch.to(task.device))
        for _ in range(args.repeats):
            task._sync()
            t0 = time.perf_counter()
            out = task.model(batch.to(task.device))
            _ = out.argmax(1).cpu()
            task._sync()
            batch_times.append((time.perf_counter() - t0) * 1e3)

    acc = sum(r["correct"] for r in rows) / len(rows)
    summary = {
        "tag": tag, **info, "model_file": os.path.abspath(args.model), "model_sha256": model_sha,
        "sample_indices": indices, "seed": args.seed, "count": len(rows), "sample_accuracy": acc,
        "per_image_ms": {"mean": statistics.mean(times), "median": statistics.median(times),
                         "min": min(times), "max": max(times)},
        "batch_of_samples_ms_median": statistics.median(batch_times),
        "batch_size": len(rows), "warmup_runs": args.warmup, "batch_repeats": args.repeats,
        "predictions": [r["predicted"] for r in rows], "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    csv_path = os.path.join(out_dir, f"inference_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json_path = os.path.join(out_dir, f"inference_{tag}.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    png_path = os.path.join(out_dir, f"samples_{tag}.png")
    saved_png = save_grid(raw_images, [r["true_label"] for r in rows], [r["predicted"] for r in rows], png_path)

    print(f"\n[infer] summary ({tag})")
    print(f"  correct on samples : {sum(r['correct'] for r in rows)}/{len(rows)} ({100 * acc:.0f}%)")
    print(f"  predictions        : {summary['predictions']}")
    print(f"  per image          : median {summary['per_image_ms']['median']:.3f} ms "
          f"(min {summary['per_image_ms']['min']:.3f}, max {summary['per_image_ms']['max']:.3f})")
    print(f"  batch of {len(rows):<2}        : median {summary['batch_of_samples_ms_median']:.3f} ms")
    print(f"  files              : {csv_path}, {json_path}" + (f", {png_path}" if saved_png else ""))


if __name__ == "__main__":
    main()
