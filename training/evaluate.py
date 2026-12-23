"""Evaluate models/best_model.pth on the held-out test split and write models/metrics.json.

    python -m training.evaluate --data-dir dataset

The Analytics and Model Information pages show these numbers automatically. They are real:
computed from your test images, never invented.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.model import get_device, load_model_for_inference
from training.data import FaceFolder
from training.metrics import binary_metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--split", default="test", help="Use the TEST split. Never evaluate on data you trained on.")
    p.add_argument("--weights", default="models/best_model.pth")
    p.add_argument("--out", default="models/metrics.json")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--face-crop", action="store_true", help="Use the same setting you trained with.")
    args = p.parse_args()

    device = get_device()
    model = load_model_for_inference(args.weights, device)
    ds = FaceFolder(args.data_dir, args.split, train=False, use_face_crop=args.face_crop)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Evaluating {len(ds)} '{args.split}' images on {device} ...")

    scores, labels = [], []
    with torch.no_grad():
        for x, y in loader:
            scores.extend(torch.sigmoid(model(x.to(device))).cpu().numpy().tolist())
            labels.extend(y.numpy().tolist())

    metrics = binary_metrics(np.array(labels), np.array(scores), threshold=args.threshold)
    metrics.update(
        {
            "split": args.split,
            "weights": Path(args.weights).name,
            "label_convention": "0=Real,1=Fake",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    auc = metrics["auc"]
    print(f"accuracy {metrics['accuracy']:.4f} | precision {metrics['precision']:.4f} | recall {metrics['recall']:.4f} "
          f"| f1 {metrics['f1']:.4f} | auc {auc if auc is None else round(auc, 4)}")
    print("confusion matrix [[TN, FP], [FN, TP]]:", metrics["confusion_matrix"])
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
