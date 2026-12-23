"""Stronger fine-tuning for higher accuracy (run on Google Colab GPU).

Changes from finetune.py:
  - the WHOLE DenseNet121 is trained (not just the last layer)
  - two learning rates: small for the pretrained backbone, larger for the new head
  - balanced sampling (each batch ~50% normal / 50% pneumonia)
  - label smoothing, early stopping on validation AUROC
  - mixed precision on GPU (faster)
  - a fixed validation split (split-seed) so several models can form an ensemble

Train 3 models with different seeds for a deep ensemble:
    python finetune_v2.py --data chest_xray --seed 1 --out weights/ens_seed1.pt
    python finetune_v2.py --data chest_xray --seed 2 --out weights/ens_seed2.pt
    python finetune_v2.py --data chest_xray --seed 3 --out weights/ens_seed3.pt
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from common import PneumoniaNet, XrayFolder, get_device, list_images
from finetune import build_augment


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="chest_xray")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--smoothing", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1, help="training seed (different per ensemble member)")
    ap.add_argument("--split-seed", type=int, default=42, help="keep the same for all ensemble members")
    ap.add_argument("--out", default="weights/ens_seed1.pt")
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = get_device()
    use_amp = device.type == "cuda"
    print("Device:", device)

    items = list_images(os.path.join(a.data, "train"))
    train_items, val_items = train_test_split(items, test_size=0.15, stratify=[y for _, y in items],
                                              random_state=a.split_seed)
    labels = np.array([y for _, y in train_items])
    n_pos, n_neg = int(labels.sum()), int(len(labels) - labels.sum())
    print(f"Train {len(train_items)} (pneumonia {n_pos}, normal {n_neg}), validation {len(val_items)}")

    # Balanced sampling: rare class (normal) is drawn as often as pneumonia
    w = np.where(labels == 1, 1.0 / n_pos, 1.0 / n_neg)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True)
    train_dl = DataLoader(XrayFolder(train_items, build_augment()), batch_size=a.batch, sampler=sampler,
                          num_workers=a.workers, pin_memory=use_amp)
    val_dl = DataLoader(XrayFolder(val_items), batch_size=a.batch, num_workers=a.workers)

    model = PneumoniaNet().to(device)
    opt = torch.optim.AdamW([
        {"params": model.features.parameters(), "lr": a.lr_backbone},
        {"params": model.head.parameters(), "lr": a.lr_head},
    ], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr_backbone, a.lr_head],
                                                total_steps=a.epochs * len(train_dl), pct_start=0.15)
    loss_fn = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    best, bad, history = -1.0, 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device), y.to(device)
            y_s = y * (1 - a.smoothing) + 0.5 * a.smoothing          # label smoothing
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = loss_fn(model(x).float(), y_s)
            opt.zero_grad()
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(y)
            if i % 50 == 0:
                print(f"  epoch {epoch} batch {i}/{len(train_dl)} loss {loss.item():.4f}")
        yv, pv = predict(model, val_dl, device)
        auc = roc_auc_score(yv, pv)
        acc = float(((pv >= 0.5) == (yv == 1)).mean())
        history.append({"epoch": epoch, "loss": total / len(train_items), "val_auroc": float(auc), "val_acc": acc})
        print(f"Epoch {epoch}: loss {total / len(train_items):.4f}, val AUROC {auc:.4f}, val accuracy {acc:.4f}")
        if auc > best:
            best, bad = auc, 0
            torch.save({"state_dict": model.state_dict(), "p_drop": model.p_drop, "val_auroc": float(auc),
                        "epoch": epoch, "unfreeze": "all", "seed": a.seed}, a.out)
            print(f"  saved best model to {a.out}")
        else:
            bad += 1
            if bad >= a.patience:
                print("Early stopping: validation AUROC stopped improving."); break

    with open(os.path.splitext(a.out)[0] + "_split.json", "w") as f:
        json.dump({"val": val_items, "history": history, "split_seed": a.split_seed}, f, indent=1)
    print(f"Done. Best validation AUROC {best:.4f}")


if __name__ == "__main__":
    main()
