"""Fine-tune ResNet18 on SDNET2018 (crack vs no crack).

Design choices:
  * Plain (unweighted) BCE so that output probabilities stay usable as fusion
    evidence; class imbalance (~15 % cracked) is handled by choosing the decision
    threshold on the validation set instead of re-weighting the loss.
  * Model selection on validation average precision (PR-AUC).
  * After training, a temperature is fitted on validation logits (temperature
    scaling) and the F1-optimal threshold is chosen on calibrated probabilities.

Usage (from the repository root):
    python -m perception.visual.train                 # full run
    python -m perception.visual.train --smoke         # quick pipeline check
"""

import os

# DataLoader workers are separate processes on Windows and each one loads its own
# BLAS runtime; with the default one-thread-per-core buffers, many workers exhaust
# memory ("OpenBLAS error: Memory allocation still failed"). Must run before numpy loads.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import random
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from perception.paths import CHECKPOINT_DIR, PROCESSED_DIR, SEED
from perception.visual.dataset import SDNETDataset, eval_transform, load_index, train_transform
from perception.visual.model import META_PATH, WEIGHTS_PATH, build_model, predict_logits, save_checkpoint


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Single scalar T minimising validation NLL of sigmoid(logits / T)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp())


def best_f1_threshold(probs: np.ndarray, labels: np.ndarray) -> float:
    grid = np.arange(0.05, 0.951, 0.01)
    scores = [f1_score(labels, probs >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def make_loaders(args) -> tuple[DataLoader, DataLoader]:
    train_df, val_df = load_index("train"), load_index("val")
    if args.smoke:
        train_df = train_df.sample(n=min(2000, len(train_df)), random_state=SEED)
        val_df = val_df.sample(n=min(1000, len(val_df)), random_state=SEED)
    common = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=True,
                  persistent_workers=args.workers > 0)
    gen = torch.Generator().manual_seed(SEED)
    train = DataLoader(SDNETDataset(train_df, train_transform()), shuffle=True, drop_last=True,
                       generator=gen, **common)
    val = DataLoader(SDNETDataset(val_df, eval_transform()), shuffle=False, **common)
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke", action="store_true", help="small subset, 2 epochs, separate checkpoint")
    args = parser.parse_args()
    if args.smoke:
        args.epochs = min(args.epochs, 2)

    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    train_loader, val_loader = make_loaders(args)
    print(f"Train {len(train_loader.dataset)} images, val {len(val_loader.dataset)} images")

    model = build_model(pretrained=True).to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.BCEWithLogitsLoss()

    out_dir = CHECKPOINT_DIR / "smoke" if args.smoke else CHECKPOINT_DIR
    weights_path = out_dir / WEIGHTS_PATH.name
    meta_path = out_dir / META_PATH.name
    history, best_ap, best_epoch = [], -1.0, -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = loss_fn(model(x).squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item() * len(y)
            n += len(y)

        logits, labels = predict_logits(model, val_loader, device)
        val_loss = float(loss_fn(logits, labels))
        probs, y_true = torch.sigmoid(logits).numpy(), labels.numpy()
        auc, ap = roc_auc_score(y_true, probs), average_precision_score(y_true, probs)
        row = {"epoch": epoch, "train_loss": round(total / n, 4), "val_loss": round(val_loss, 4),
               "val_auc": round(auc, 4), "val_ap": round(ap, 4), "seconds": round(time.time() - t0, 1)}
        history.append(row)
        improved = ap > best_ap
        if improved:
            best_ap, best_epoch = ap, epoch
            save_checkpoint(model, {}, weights_path, meta_path)
        print(f"epoch {epoch:>2}  train_loss {row['train_loss']:.4f}  val_loss {row['val_loss']:.4f}  "
              f"val_auc {auc:.4f}  val_ap {ap:.4f}  {row['seconds']:.0f}s{'  *' if improved else ''}")

    # Calibrate the best model on the validation set
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    logits, labels = predict_logits(model, val_loader, device)
    temperature = fit_temperature(logits, labels)
    calibrated = torch.sigmoid(logits / temperature).numpy()
    threshold = best_f1_threshold(calibrated, labels.numpy())
    meta = {
        "architecture": "resnet18", "pretrained": "IMAGENET1K_V1", "image_size": 224,
        "best_epoch": best_epoch, "val_ap": round(best_ap, 4), "temperature": round(temperature, 4),
        "threshold": round(threshold, 2), "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "weight_decay": args.weight_decay, "seed": SEED, "smoke": args.smoke,
    }
    save_checkpoint(model, meta, weights_path, meta_path)

    hist_path = (PROCESSED_DIR / "visual" / ("train_history_smoke.csv" if args.smoke else "train_history.csv"))
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    print(f"\nBest epoch {best_epoch} (val AP {best_ap:.4f}); temperature {temperature:.3f}; "
          f"F1-optimal threshold {threshold:.2f}")
    print(f"Saved {weights_path} and {meta_path}")


if __name__ == "__main__":
    main()
