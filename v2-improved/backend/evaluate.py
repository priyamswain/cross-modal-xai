"""Steps 1 and 4: measure the model on a real labelled test set.

Before improving (the app's current pretrained model):
    python evaluate.py --data chest_xray/test --model pretrained
After fine-tuning and calibration:
    python evaluate.py --data chest_xray/test --model finetuned --weights weights/pneumonia_densenet.pt
Then compare results/pretrained/metrics.json with results/finetuned/metrics.json.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchxrayvision as xrv
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from common import (PRETRAINED, XrayFolder, binary_entropy, expected_calibration_error,
                    get_device, list_images, load_finetuned)


@torch.no_grad()
def scores_pretrained(loader, device):
    model = xrv.models.DenseNet(weights=PRETRAINED).to(device).eval()
    idx = model.pathologies.index("Pneumonia")
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device))[:, idx].cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), None


@torch.no_grad()
def scores_finetuned(loader, device, weights):
    model = load_finetuned(weights, device)
    cal_path = os.path.join(os.path.dirname(weights), "calibration.json")
    cal = json.load(open(cal_path)) if os.path.exists(cal_path) else {"temperature": 1.0, "mc_passes": 10}
    ys, ps, ents = [], [], []
    for x, y in loader:
        mean, ent, _ = model.mc_predict(x.to(device), cal["mc_passes"], cal["temperature"])
        ps.append(mean.cpu()); ents.append(ent.cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), (torch.cat(ents).numpy(), cal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="chest_xray/test")
    ap.add_argument("--model", choices=["pretrained", "finetuned"], default="pretrained")
    ap.add_argument("--weights", default="weights/pneumonia_densenet.pt")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    out = os.path.join("results", a.model)
    os.makedirs(out, exist_ok=True)
    device = get_device()

    items = list_images(a.data)
    dl = DataLoader(XrayFolder(items), batch_size=a.batch, num_workers=2)
    print(f"Evaluating {a.model} model on {len(items)} images ({device})")
    if a.model == "pretrained":
        y, p, extra = scores_pretrained(dl, device)
    else:
        y, p, extra = scores_finetuned(dl, device, a.weights)

    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    fpr, tpr, thr = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))   # Youden's J: best balance of sensitivity and specificity
    m = {
        "model": a.model, "images": len(y),
        "auroc": float(roc_auc_score(y, p)),
        "accuracy": float((pred == y).mean()),
        "sensitivity": float(tp / (tp + fn)),   # pneumonia cases caught
        "specificity": float(tn / (tn + fp)),   # normal cases correctly cleared
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "ece": expected_calibration_error(p, y),
        "best_threshold_youden": float(thr[best]),
    }
    if extra is not None:
        ent, cal = extra
        if "entropy_threshold" in cal:
            flagged = ent > cal["entropy_threshold"]
            correct = pred == y
            m["deferral"] = {
                "entropy_threshold": cal["entropy_threshold"],
                "flagged_fraction": float(flagged.mean()),
                "accuracy_on_kept": float(correct[~flagged].mean()) if (~flagged).any() else None,
                "error_rate_in_flagged": float((~correct[flagged]).mean()) if flagged.any() else None,
                "error_rate_overall": float((~correct).mean()),
            }

    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    print(json.dumps(m, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(fpr, tpr, color="#0B7A78", lw=2, label=f"AUROC {m['auroc']:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (sensitivity)", title="ROC curve")
    ax[0].legend()
    cm = np.array([[tn, fp], [fn, tp]])
    ax[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, str(v), ha="center", va="center", fontsize=16,
                   color="white" if v > cm.max() / 2 else "black")
    ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Pneumonia"],
              yticklabels=["Normal", "Pneumonia"], xlabel="Predicted", ylabel="Actual",
              title="Confusion matrix (threshold 0.5)")
    plt.tight_layout(); plt.savefig(os.path.join(out, "roc_confusion.png"), dpi=150)
    print(f"Saved {out}/metrics.json and {out}/roc_confusion.png")


if __name__ == "__main__":
    main()
