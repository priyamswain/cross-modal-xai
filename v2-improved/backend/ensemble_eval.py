"""Evaluate a deep ensemble with test-time augmentation and a validation-tuned threshold.

    python ensemble_eval.py --weights weights/ens_seed1.pt weights/ens_seed2.pt weights/ens_seed3.pt

Rules kept honest:
  - the decision threshold is chosen on the VALIDATION split only, never on the test set
  - the test set is used once, at the end
Also reports ensemble disagreement as uncertainty and the effect of deferring unsure cases.
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from common import XrayFolder, binary_entropy, get_device, list_images, load_finetuned


def tta_views(x):
    """Original + small shifts and zooms (no left-right flip: the heart is on the left)."""
    views = [x]
    for dx, dy in ((8, 0), (-8, 0), (0, 8)):
        views.append(torch.roll(x, shifts=(dy, dx), dims=(2, 3)))
    z = torch.nn.functional.interpolate(x, scale_factor=1.06, mode="bilinear", align_corners=False)
    o = (z.shape[-1] - x.shape[-1]) // 2
    views.append(z[..., o:o + x.shape[-2], o:o + x.shape[-1]])
    return views


@torch.no_grad()
def ensemble_probs(models, loader, device, tta=True, mc_passes=0, label=""):
    ys, means, member_probs = [], [], []
    n = len(loader)
    for bi, (x, y) in enumerate(loader):
        if bi % 5 == 0 or bi == n - 1:
            print(f"  {label} batch {bi + 1}/{n}", flush=True)
        x = x.to(device)
        per_model = []
        for m in models:
            views = tta_views(x) if tta else [x]
            if mc_passes:
                p = torch.stack([m.mc_predict(v, mc_passes)[0] for v in views]).mean(0)
            else:
                p = torch.stack([torch.sigmoid(m(v)) for v in views]).mean(0)
            per_model.append(p.cpu())
        per_model = torch.stack(per_model)          # [models, B]
        member_probs.append(per_model); means.append(per_model.mean(0)); ys.append(y)
    return torch.cat(ys).numpy().astype(int), torch.cat(means).numpy(), torch.cat(member_probs, 1).numpy()


def report(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "accuracy": float((pred == y).mean()), "auroc": float(roc_auc_score(y, p)),
            "sensitivity": float(tp / (tp + fn)), "specificity": float(tn / (tn + fp)),
            "precision": float(tp / max(tp + fp, 1)), "f1": float(f1_score(y, pred)),
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default="chest_xray")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="data loader workers (0 is safest on a Mac)")
    ap.add_argument("--mc-passes", type=int, default=0, help="also apply MC Dropout inside each model")
    ap.add_argument("--rule", choices=["accuracy", "youden", "default"], default="youden",
                    help="decision threshold: max validation accuracy, Youden's J on validation, or the fixed default 0.5")
    ap.add_argument("--defer", type=float, default=0.10, help="share of validation cases to flag as uncertain")
    ap.add_argument("--out", default="results/ensemble")
    a = ap.parse_args()
    device = get_device()
    models = [load_finetuned(w, device) for w in a.weights]
    print(f"Ensemble of {len(models)} model(s) on {device}; TTA {'off' if a.no_tta else 'on'}")

    split = json.load(open(os.path.splitext(a.weights[0])[0] + "_split.json"))
    val_dl = DataLoader(XrayFolder([tuple(i) for i in split["val"]]), batch_size=a.batch, num_workers=a.workers)
    test_dl = DataLoader(XrayFolder(list_images(os.path.join(a.data, "test"))), batch_size=a.batch, num_workers=a.workers)

    # 1. Choose the threshold on validation only
    yv, pv, _ = ensemble_probs(models, val_dl, device, not a.no_tta, a.mc_passes, "validation")
    cands = np.linspace(0.01, 0.99, 197)
    accs = np.array([((pv >= t).astype(int) == yv).mean() for t in cands])
    sens = np.array([((pv >= t) & (yv == 1)).sum() / max((yv == 1).sum(), 1) for t in cands])
    spec = np.array([((pv < t) & (yv == 0)).sum() / max((yv == 0).sum(), 1) for t in cands])
    thr_acc = float(cands[int(np.argmax(accs))])
    thr_youden = float(cands[int(np.argmax(sens + spec - 1))])
    thr = {"youden": thr_youden, "accuracy": thr_acc, "default": 0.5}[a.rule]
    print(f"Validation thresholds: max-accuracy {thr_acc:.3f}, Youden (balanced) {thr_youden:.3f}")
    print(f"Using the '{a.rule}' rule: threshold {thr:.3f}")
    ent_val = binary_entropy(torch.tensor(pv)).numpy()
    ent_thr = float(np.quantile(ent_val, 1 - a.defer))
    print(f"Uncertainty threshold chosen on validation: entropy > {ent_thr:.4f} flags {a.defer:.0%} of cases")

    # 2. Test once
    yt, pt, members = ensemble_probs(models, test_dl, device, not a.no_tta, a.mc_passes, "test")
    res = {"models": a.weights, "tta": not a.no_tta, "mc_passes": a.mc_passes,
           "rule": a.rule, "at_0.5": report(yt, pt, 0.5), "at_val_threshold": report(yt, pt, thr),
           "at_accuracy_rule": report(yt, pt, thr_acc), "at_youden_rule": report(yt, pt, thr_youden)}

    # 3. Uncertainty: entropy of the ensemble mean + disagreement between members
    ent = binary_entropy(torch.tensor(pt)).numpy()
    wrong = (pt >= thr).astype(int) != yt
    order = np.argsort(-ent)
    defer = {}
    for f in (0.05, 0.10, 0.15):
        k = int(round(f * len(yt)))
        kept = order[k:]
        defer[f"{int(f*100)}%"] = {"accuracy_on_kept": float(1 - wrong[kept].mean()),
                                   "error_rate_in_flagged": float(wrong[order[:k]].mean())}
    res["deferral"] = defer
    flagged = ent > ent_thr
    res["entropy_threshold"] = ent_thr
    res["at_entropy_threshold"] = {"flagged_fraction": float(flagged.mean()),
        "accuracy_on_kept": float(1 - wrong[~flagged].mean()) if (~flagged).any() else None,
        "error_rate_in_flagged": float(wrong[flagged].mean()) if flagged.any() else None,
        "error_rate_overall": float(wrong.mean())}
    res["mean_member_std"] = float(members.std(0).mean()) if len(models) > 1 else 0.0

    os.makedirs(a.out, exist_ok=True)
    res["models"] = [os.path.basename(w) for w in a.weights]
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    r = res["at_val_threshold"]
    print("\n=== Test set (624 images), threshold from validation ===")
    for k in ("accuracy", "auroc", "sensitivity", "specificity", "precision", "f1"):
        print(f"{k:12} {r[k]:.4f}")
    print("confusion   ", r["confusion"])
    print(f"(rule comparison - max-accuracy rule: {res['at_accuracy_rule']['accuracy']:.4f}, "
          f"Youden rule: {res['at_youden_rule']['accuracy']:.4f}, plain 0.5: {res['at_0.5']['accuracy']:.4f})")
    print("\nSending the most uncertain cases to a radiologist:")
    for f, d in defer.items():
        print(f"  flag {f:>4}: accuracy on kept cases {d['accuracy_on_kept']:.4f}, "
              f"error rate in flagged {d['error_rate_in_flagged']:.1%}")
    x = res["at_entropy_threshold"]
    print(f"\nWith the validation uncertainty threshold: {x['flagged_fraction']:.1%} flagged, "
          f"accuracy on kept {x['accuracy_on_kept']:.4f}")
    print(f"\nSaved {a.out}/metrics.json")


if __name__ == "__main__":
    main()
