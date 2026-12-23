"""Step 2: fine-tune DenseNet121 for pneumonia on a real labelled dataset.

Example (Colab GPU, full data):
    python finetune.py --data chest_xray --epochs 8
Example (MacBook CPU, small subset):
    python finetune.py --data chest_xray --epochs 3 --subset 800 --unfreeze head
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
from torch.utils.data import DataLoader
from torchvision import transforms

from common import PneumoniaNet, XrayFolder, get_device, list_images


class RandomBrightness:
    """Small brightness/contrast change, like different X-ray machines."""
    def __call__(self, x):
        return (x * random.uniform(0.9, 1.1) + random.uniform(-50, 50)).clamp(-1024, 1024)


def build_augment():
    # No horizontal flip: the heart is on the left, so flipping makes unreal anatomy.
    return transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=-1024.0),
        RandomBrightness(),
    ])


def set_trainable(model, mode):
    """head = only the new layer; block4 = also the last dense block; all = everything."""
    for name, p in model.named_parameters():
        if mode == "all" or name.startswith("head"):
            p.requires_grad = True
        elif mode == "block4":
            p.requires_grad = name.startswith(("features.denseblock4", "features.norm5"))
        else:
            p.requires_grad = False


@torch.no_grad()
def val_auc(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu())
        ys.append(y)
    return roc_auc_score(torch.cat(ys).numpy(), torch.cat(ps).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="chest_xray", help="folder with train/ and test/")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--unfreeze", choices=["head", "block4", "all"], default="block4")
    ap.add_argument("--subset", type=int, default=0, help="use only N training images (for a CPU)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="weights/pneumonia_densenet.pt")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = get_device()
    print("Device:", device)

    # The Kaggle val/ folder has only 16 images, so make our own 15% validation split.
    items = list_images(os.path.join(a.data, "train"))
    labels = [y for _, y in items]
    train_items, val_items = train_test_split(items, test_size=0.15, stratify=labels, random_state=a.seed)
    if a.subset:
        train_items = train_test_split(train_items, train_size=a.subset,
                                       stratify=[y for _, y in train_items], random_state=a.seed)[0]
    n_pos = sum(y for _, y in train_items)
    n_neg = len(train_items) - n_pos
    print(f"Train {len(train_items)} (pneumonia {n_pos}, normal {n_neg}), validation {len(val_items)}")

    train_dl = DataLoader(XrayFolder(train_items, build_augment()), batch_size=a.batch,
                          shuffle=True, num_workers=a.workers)
    val_dl = DataLoader(XrayFolder(val_items), batch_size=a.batch, num_workers=a.workers)

    model = PneumoniaNet().to(device)
    set_trainable(model, a.unfreeze)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}")

    # Class weighting: the dataset has about 3x more pneumonia than normal images.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    best, history = -1.0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y)
            if i % 20 == 0:
                print(f"  epoch {epoch} batch {i}/{len(train_dl)} loss {loss.item():.4f}")
        sched.step()
        auc = val_auc(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": total / len(train_items), "val_auroc": auc})
        print(f"Epoch {epoch}: train loss {total / len(train_items):.4f}, validation AUROC {auc:.4f}")
        if auc > best:
            best = auc
            torch.save({"state_dict": model.state_dict(), "p_drop": model.p_drop,
                        "val_auroc": float(auc), "epoch": epoch, "unfreeze": a.unfreeze}, a.out)
            print(f"  saved best model to {a.out}")

    # calibrate.py needs the same validation images, never the test set.
    with open(os.path.splitext(a.out)[0] + "_split.json", "w") as f:
        json.dump({"val": val_items, "history": history}, f, indent=1)
    print(f"Done. Best validation AUROC {best:.4f}")


if __name__ == "__main__":
    main()
