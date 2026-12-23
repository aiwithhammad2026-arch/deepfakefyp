"""Train the EfficientNet-B0 deepfake classifier and write models/best_model.pth.

Run from the project root (the folder that contains app.py):

    python -m training.train --data-dir dataset --epochs 8

Dataset layout (folder names must be exactly 'real' and 'fake'):

    dataset/train/real  dataset/train/fake
    dataset/val/real    dataset/val/fake
    dataset/test/real   dataset/test/fake      (used later by training.evaluate)

Two-stage fine-tuning (uses the helpers already in models/model.py):
    stage 1  backbone frozen, only the new head is trained   (--freeze-epochs)
    stage 2  whole network trained with a small learning rate + cosine decay
The checkpoint with the best validation AUC is saved in the format backend/detector.py expects.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from models.model import build_model, get_device, save_checkpoint
from training.data import FaceFolder
from training.metrics import binary_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="Folder containing train/ and val/ (and test/).")
    p.add_argument("--out", default="models/best_model.pth", help="Where to save the best checkpoint.")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--freeze-epochs", type=int, default=1, help="Epochs with the backbone frozen (head only).")
    p.add_argument("--batch-size", type=int, default=32, help="Lower this (e.g. 16 or 8) if you run out of memory.")
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3, help="Stop after this many epochs without improvement.")
    p.add_argument("--num-workers", type=int, default=0 if sys.platform == "win32" else 2)
    p.add_argument("--face-crop", action="store_true", help="Haar face crop before resizing (use for full-frame data).")
    p.add_argument(
        "--resume",
        default=None,
        help="Checkpoint (.pth) to continue training from. Runs full fine-tuning epochs from best_epoch+1 to --epochs.",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, bn_eval=False):
    """One pass over `loader`. Trains when an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    if training and bn_eval:
        model.backbone.features.eval()  # keep BatchNorm statistics fixed while the backbone is frozen

    use_amp = device.type == "cuda"
    total_loss, seen = 0.0, 0
    scores: list[float] = []
    labels: list[float] = []

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
            scores.extend(torch.sigmoid(logits.detach().float()).cpu().numpy().tolist())
            labels.extend(y.cpu().numpy().tolist())

    metrics = binary_metrics(np.array(labels), np.array(scores))
    metrics["loss"] = total_loss / max(1, seen)
    return metrics


def main() -> None:
    args = parse_args()
    if args.epochs <= args.freeze_epochs and not args.resume:
        sys.exit("--epochs must be larger than --freeze-epochs.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    print(f"Device: {device}" + ("  (CPU training is slow: try a small dataset first)" if device.type == "cpu" else ""))

    train_ds = FaceFolder(args.data_dir, "train", train=True, use_face_crop=args.face_crop)
    val_ds = FaceFolder(args.data_dir, "val", train=False, use_face_crop=args.face_crop)
    counts = train_ds.count_by_label()
    print(f"Train: {len(train_ds)} images (real={counts[0]}, fake={counts[1]}) | Val: {len(val_ds)} images")
    if counts[0] == 0 or counts[1] == 0:
        sys.exit("Training data needs images in BOTH train/real and train/fake.")

    loader_kw = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(pretrained=True, device=device)  # downloads ImageNet weights on first run (internet needed)
    resumed_best: float | None = None
    start_epoch = 1
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            sys.exit(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(str(resume_path), map_location=device, weights_only=True)
        if not isinstance(ckpt, dict) or not isinstance(ckpt.get("model_state"), dict):
            sys.exit("Resume checkpoint must be a dict containing 'model_state' (weights_only=True compatible).")
        model.load_state_dict(ckpt["model_state"], strict=True)
        ckpt_metrics = ckpt.get("metrics") if isinstance(ckpt.get("metrics"), dict) else {}
        resumed_auc = ckpt_metrics.get("val_auc")
        resumed_best = float(resumed_auc) if isinstance(resumed_auc, (int, float)) else None
        if resumed_best is not None and not np.isfinite(resumed_best):
            resumed_best = None
        start_epoch = int(ckpt.get("epoch") or 0) + 1
        if start_epoch > args.epochs:
            sys.exit(f"Checkpoint is already at epoch {start_epoch - 1}; pass a larger --epochs to continue.")
        print(f"Resuming weights from {resume_path.name} (epoch {start_epoch - 1}, val AUC {resumed_best}).")
    pos_weight = torch.tensor(counts[0] / counts[1], dtype=torch.float32, device=device)  # balances real/fake counts
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    optimizer, scheduler, phase = None, None, None
    best_score, best_epoch, bad_epochs = (resumed_best if resumed_best is not None else float("-inf")), start_epoch - 1, 0
    history: list[dict] = []
    started = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        wanted = "full" if args.resume else ("head" if epoch <= args.freeze_epochs else "full")
        if wanted != phase:
            phase = wanted
            if phase == "head":
                model.freeze_backbone()
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad], lr=args.head_lr, weight_decay=1e-4
                )
                scheduler = None
            else:
                model.unfreeze_backbone()
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
                full_epochs = max(1, args.epochs - (start_epoch - 1 if args.resume else args.freeze_epochs))
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=full_epochs)
            print(f"--- stage: {'head only (backbone frozen)' if phase == 'head' else 'full fine-tuning'} ---")

        tr = run_epoch(model, train_loader, device, criterion, optimizer, scaler, bn_eval=(phase == "head"))
        va = run_epoch(model, val_loader, device, criterion)
        if scheduler is not None:
            scheduler.step()

        val_auc = va["auc"]
        score = val_auc if val_auc is not None else -va["loss"]
        if not np.isfinite(score):
            score = float("-inf")
        improved = score > best_score
        print(
            f"epoch {epoch:>2}/{args.epochs} | train loss {tr['loss']:.4f} acc {tr['accuracy']:.4f} | "
            f"val loss {va['loss']:.4f} acc {va['accuracy']:.4f} auc {val_auc if val_auc is None else round(val_auc, 4)}"
            + ("  <- best" if improved else "")
        )
        history.append({"epoch": epoch, "phase": phase, "train": {k: tr[k] for k in ("loss", "accuracy")},
                        "val": {k: va[k] for k in ("loss", "accuracy", "precision", "recall", "f1", "auc")}})

        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            save_checkpoint(
                args.out, model, optimizer, epoch,
                metrics={"val_loss": va["loss"], "val_accuracy": va["accuracy"], "val_auc": val_auc,
                         "label_convention": "0=Real,1=Fake"},
            )
        else:
            bad_epochs += 1
            if phase == "full" and bad_epochs >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    log_path = Path(args.out).with_name("training_log.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        json.dumps(
            {"finished_at": datetime.now(timezone.utc).isoformat(), "best_epoch": best_epoch,
             "seconds": round(time.time() - started, 1), "resumed_from": args.resume,
             "args": vars(args), "history": history},
            indent=2,
        ),
        encoding="utf-8",
    )
    if best_epoch == 0 or not Path(args.out).is_file():
        sys.exit("Training finished without a valid checkpoint (no finite validation score). No weights were saved.")
    print(f"\nBest epoch: {best_epoch}. Weights saved to {args.out}")
    print("Next: python -m training.evaluate --data-dir", args.data_dir, " (writes models/metrics.json for the Analytics page)")


if __name__ == "__main__":
    main()
