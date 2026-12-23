"""Step 3: calibrate confidence and choose the "send to radiologist" threshold from data.

1. Temperature scaling: makes "70% sure" mean right about 70% of the time.
2. Entropy threshold: picks the cutoff so that the cases the model keeps reach a
   target accuracy, while sending as few cases as possible to a human.

Uses the validation split saved by finetune.py (never the test set).
    python calibrate.py --weights weights/pneumonia_densenet.pt --target-acc 0.95
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common import XrayFolder, expected_calibration_error, get_device, load_finetuned


def fit_temperature(logits, labels):
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(logits / log_t.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/pneumonia_densenet.pt")
    ap.add_argument("--passes", type=int, default=10)
    ap.add_argument("--target-acc", type=float, default=0.95,
                    help="accuracy wanted on the cases the model decides itself")
    ap.add_argument("--max-defer", type=float, default=0.30,
                    help="never send more than this fraction of cases to a human")
    ap.add_argument("--out", default="results/calibration")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = get_device()

    model = load_finetuned(a.weights, device)
    split = json.load(open(os.path.splitext(a.weights)[0] + "_split.json"))
    dl = DataLoader(XrayFolder([tuple(i) for i in split["val"]]), batch_size=16)

    logits, labels, feats = [], [], []
    with torch.no_grad():
        for x, y in dl:
            f = model.embed(x.to(device))
            feats.append(f.cpu()); labels.append(y)
            logits.append(model.head(f).squeeze(1).cpu())
    logits, labels, feats = torch.cat(logits), torch.cat(labels), torch.cat(feats)

    # 1. Temperature scaling
    T = fit_temperature(logits, labels)
    ece_before = expected_calibration_error(torch.sigmoid(logits).numpy(), labels.numpy())
    ece_after = expected_calibration_error(torch.sigmoid(logits / T).numpy(), labels.numpy())
    print(f"Temperature {T:.3f}: ECE {ece_before:.4f} -> {ece_after:.4f} (lower is better)")

    # 2. Monte Carlo Dropout entropy on the validation set (backbone already computed)
    with torch.no_grad():
        f = feats.to(device)
        probs = torch.stack([torch.sigmoid(model.head(F.dropout(f, model.p_drop, training=True)).squeeze(1) / T)
                             for _ in range(a.passes)]).mean(0).cpu()
    p = probs.clamp(1e-7, 1 - 1e-7)
    ent = (-(p * p.log() + (1 - p) * (1 - p).log())).numpy()
    correct = ((probs.numpy() >= 0.5) == (labels.numpy() == 1))

    # Risk-coverage sweep: defer the most uncertain cases first
    order = np.argsort(ent)
    n = len(ent)
    rows = []
    for keep in range(n, 0, -1):
        kept = order[:keep]
        rows.append({"threshold": float(ent[order[keep - 1]]), "coverage": keep / n,
                     "deferred": 1 - keep / n, "acc_kept": float(correct[kept].mean()),
                     "err_in_deferred": float((~correct[order[keep:]]).mean()) if keep < n else None})

    ok = [r for r in rows if r["acc_kept"] >= a.target_acc and r["deferred"] <= a.max_defer]
    chosen = max(ok, key=lambda r: r["coverage"]) if ok else min(
        [r for r in rows if r["deferred"] <= a.max_defer], key=lambda r: -r["acc_kept"])
    print(f"Accuracy with no deferral: {correct.mean():.3f}")
    print(f"Chosen entropy threshold {chosen['threshold']:.3f}: defers {chosen['deferred']:.1%} of cases, "
          f"accuracy on kept cases {chosen['acc_kept']:.3f}")
    if chosen["err_in_deferred"] is not None:
        print(f"  error rate among deferred cases {chosen['err_in_deferred']:.1%} "
              f"(vs {1 - correct.mean():.1%} overall: higher means the flag targets real mistakes)")

    cfg = {"temperature": T, "entropy_threshold": chosen["threshold"], "mc_passes": a.passes,
           "target_acc": a.target_acc, "val_deferred": chosen["deferred"], "val_acc_kept": chosen["acc_kept"],
           "ece_before": ece_before, "ece_after": ece_after}
    json.dump(cfg, open(os.path.join(os.path.dirname(a.weights), "calibration.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(a.out, "risk_coverage.json"), "w"))

    plt.figure(figsize=(6, 4))
    plt.plot([r["deferred"] * 100 for r in rows], [r["acc_kept"] * 100 for r in rows], color="#0B7A78")
    plt.axvline(chosen["deferred"] * 100, color="#F28C28", ls="--", label="chosen threshold")
    plt.xlabel("% of cases sent to radiologist"); plt.ylabel("Accuracy on cases kept (%)")
    plt.title("Deferring uncertain cases raises accuracy"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "risk_coverage.png"), dpi=150)
    print(f"Saved calibration.json next to the weights and plots in {a.out}/")


if __name__ == "__main__":
    main()
