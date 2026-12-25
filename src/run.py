"""All experiments (GPU recommended; ~1.5 h on an RTX 3050 laptop GPU).

  python -m src.run           # full
  SMOKE=1 python -m src.run   # 1 epoch on a subset
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score

from src.data import BANDS, CLASSES, RGB, ROOT, band_stats, handcrafted, load, random_split, spatial_split
from src.model import Patches, place_rgb_weights, resnet18

SMOKE = os.environ.get("SMOKE") == "1"
EPOCHS = 1 if SMOKE else 12
DEV = "cuda" if torch.cuda.is_available() else "cpu"
GROUPS = {"visible RGB (B02-B04)": [1, 2, 3], "red edge (B05-B07, B8A)": [4, 5, 6, 8], "near infrared (B08)": [7],
          "short-wave infrared (B11, B12)": [11, 12], "atmospheric (B01, B09, B10)": [0, 9, 10]}


def train_cnn(X, y, tr, va, bands, mu, sd, pretrained=True, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = resnet18(len(bands), pretrained=pretrained)
    if pretrained and len(bands) == 13:
        from torchvision.models import ResNet18_Weights, resnet18 as tv
        rgb_w = tv(weights=ResNet18_Weights.IMAGENET1K_V1).conv1.weight.data
        place_rgb_weights(model, [3, 2, 1], rgb_w, 13)     # model's R,G,B filters onto B04, B03, B02
    model = model.to(DEV)
    dl = torch.utils.data.DataLoader(Patches(X, y, tr, bands, mu, sd, augment=True), batch_size=128, shuffle=True,
                                     num_workers=2, drop_last=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=EPOCHS * len(dl))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    best, best_state = -1, None
    for ep in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = float((predict(model, X, y, va, bands, mu, sd) == y[va]).mean())
        print(f"   epoch {ep + 1}: val {acc:.4f}", flush=True)
        if acc > best:
            best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, X, y, idx, bands, mu, sd, shuffle_bands=None, seed=0):
    model.eval()
    dl = torch.utils.data.DataLoader(Patches(X, y, idx, bands, mu, sd), batch_size=256, num_workers=2)
    rng = torch.Generator().manual_seed(seed)
    out = []
    for xb, _ in dl:
        if shuffle_bands:
            # permutation importance: give these bands another patch's values
            perm = torch.randperm(len(xb), generator=rng)
            xb[:, shuffle_bands] = xb[perm][:, shuffle_bands]
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            out.append(model(xb.to(DEV)).argmax(1).cpu())
    return torch.cat(out).numpy()


def scores(pred, y, idx):
    return {"accuracy": round(float((pred == y[idx]).mean()), 4),
            "macro_f1": round(float(f1_score(y[idx], pred, average="macro")), 4)}


def main():
    t0 = time.time()
    X, y, lon, lat = load()
    n = len(y)
    if SMOKE:
        keep = np.random.default_rng(0).choice(n, 3000, replace=False)
    splits = {"random": random_split(n), "spatial": spatial_split(lon, lat, y)[:3]}
    _, _, _, cells = spatial_split(lon, lat, y)
    if SMOKE:
        splits = {k: tuple(np.intersect1d(s, keep) for s in v) for k, v in splits.items()}
    out = {"patches": int(n), "cells": int(len(np.unique(cells))), "epochs": EPOCHS,
           "split_sizes": {k: [len(s) for s in v] for k, v in splits.items()},
           "test_class_counts": {k: np.bincount(y[v[2]], minlength=10).tolist() for k, v in splits.items()}}
    print(out, flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    np.savez(ROOT / "results" / "split_cells.npz", lon=lon, lat=lat, test_spatial=splits["spatial"][2])

    out["results"] = {}
    models = {}
    for sname, (tr, va, te) in splits.items():
        mu, sd = band_stats(X, tr)
        res = {}
        # 1) classic remote sensing: random forest on band statistics + NDVI / NDWI / NDBI
        t = time.time()
        rf = RandomForestClassifier(n_estimators=300 if not SMOKE else 50, n_jobs=-1, random_state=0)
        rf.fit(handcrafted(X, tr), y[tr])
        res["Random forest (band stats + indices)"] = {**scores(rf.predict(handcrafted(X, te)), y, te),
                                                       "minutes": round((time.time() - t) / 60, 1)}
        print(sname, "RF", res["Random forest (band stats + indices)"], flush=True)
        # 2) CNNs
        for name, bands, pre in [("ResNet-18, RGB, ImageNet-pretrained", RGB, True),
                                 ("ResNet-18, 13 bands, ImageNet-pretrained", list(range(13)), True),
                                 ("ResNet-18, 13 bands, from scratch", list(range(13)), False)]:
            t = time.time()
            print(sname, name, flush=True)
            m = train_cnn(X, y, tr, va, bands, mu, sd, pretrained=pre)
            pred = predict(m, X, y, te, bands, mu, sd)
            res[name] = {**scores(pred, y, te), "minutes": round((time.time() - t) / 60, 1)}
            print(sname, name, res[name], flush=True)
            models[(sname, name)] = (m, bands, mu, sd, pred)
        out["results"][sname] = res

    # 3) which bands matter? permutation importance on the spatial-split 13-band model
    m, bands, mu, sd, pred = models[("spatial", "ResNet-18, 13 bands, ImageNet-pretrained")]
    te = splits["spatial"][2]
    base = float((pred == y[te]).mean())
    out["band_importance"] = {g: round(base - float((predict(m, X, y, te, bands, mu, sd, shuffle_bands=b) == y[te]).mean()), 4)
                              for g, b in GROUPS.items()}
    print("band importance", out["band_importance"], flush=True)

    # 4) per-class view of the best spatial model
    best = max(out["results"]["spatial"], key=lambda k: out["results"]["spatial"][k]["accuracy"])
    pred_best = models[("spatial", best)][4] if ("spatial", best) in models else pred
    cm = confusion_matrix(y[te], pred_best, labels=range(10))
    out["best_spatial_model"] = best
    out["per_class_f1"] = dict(zip(CLASSES, np.round(f1_score(y[te], pred_best, average=None, labels=range(10)), 3).tolist()))
    off = [(CLASSES[i], CLASSES[j], int(cm[i, j])) for i in range(10) for j in range(10) if i != j]
    out["top_confusions"] = sorted(off, key=lambda t: -t[2])[:6]
    out["confusion"] = cm.tolist()
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    torch.save(m.state_dict(), ROOT / "results" / "resnet18_13band_spatial.pt")
    from src.plots import make_all
    make_all(out, ROOT / "results" / "split_cells.npz", ROOT / "assets")
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
