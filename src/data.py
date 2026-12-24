"""EuroSAT: 27,000 Sentinel-2 patches (64×64 px, 10 m/px), 10 land-use classes, 13 spectral bands.

The multispectral GeoTIFFs keep their map coordinates, which makes a
*spatial* split possible: whole regions go to test, so the model can't score
well by recognising a neighbouring patch of the same field. Patches are stored
once as a uint16 memmap (2.9 GB on disk) so they never all sit in RAM.
"""
from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
URL = "https://zenodo.org/records/7711810/files/EuroSAT_MS.zip"
CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
           "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]
# Sentinel-2 band order in EuroSAT_MS
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B08A", "B09", "B10", "B11", "B12"]
RGB = [3, 2, 1]          # B04 red, B03 green, B02 blue
NIR, RED = 7, 3


def download():
    z = DATA / "EuroSAT_MS.zip"
    if not z.exists():
        DATA.mkdir(exist_ok=True)
        subprocess.run(["wget", "-q", "-c", "-O", str(z), URL], check=True)
    return z


def build_cache():
    """Read every GeoTIFF once → data/ms.u16 (memmap), labels, and lon/lat of each patch centre."""
    meta_path = DATA / "meta.json"
    if meta_path.exists():
        return
    import rasterio
    from rasterio.warp import transform as warp
    z = download()
    out_dir = DATA / "EuroSAT_MS"
    if not out_dir.exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(DATA)
        out_dir = next(p for p in DATA.iterdir() if p.is_dir() and "MS" in p.name)
    files = sorted(out_dir.rglob("*.tif"))
    n = len(files)
    X = np.lib.format.open_memmap(DATA / "ms.npy", mode="w+", dtype=np.uint16, shape=(n, 13, 64, 64))
    y = np.zeros(n, np.int64)
    lon = np.zeros(n)
    lat = np.zeros(n)
    for i, f in enumerate(files):
        with rasterio.open(f) as src:
            X[i] = src.read()
            cx, cy = src.xy(src.height // 2, src.width // 2)
            (lo,), (la,) = warp(src.crs, "EPSG:4326", [cx], [cy])
        y[i] = CLASSES.index(f.parent.name)
        lon[i], lat[i] = lo, la
        if i % 3000 == 0:
            print(f"cached {i}/{n}", flush=True)
    X.flush()
    np.savez(DATA / "labels.npz", y=y, lon=lon, lat=lat, files=np.array([f.name for f in files]))
    meta_path.write_text(json.dumps({"n": n}))


def load():
    build_cache()
    X = np.load(DATA / "ms.npy", mmap_mode="r")
    z = np.load(DATA / "labels.npz")
    return X, z["y"], z["lon"], z["lat"]


def random_split(n, seed=0, test=0.2, val=0.1):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    nt, nv = int(test * n), int(val * n)
    return p[nt + nv:], p[nt:nt + nv], p[:nt]


def spatial_split(lon, lat, y, cell_deg=0.5, seed=0, test=0.2, val=0.1):
    """Group patches into 0.5° grid cells (~35-55 km) and assign whole cells to train / val / test.

    Cells are shuffled and added to test until it holds ~20% of patches, so test
    regions are geographically separate from training regions."""
    cells = np.floor(lon / cell_deg).astype(int) * 100000 + np.floor(lat / cell_deg).astype(int)
    uniq = np.unique(cells)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(y)
    test_cells, val_cells, count = set(), set(), 0
    sizes = {c: int((cells == c).sum()) for c in uniq}
    for c in uniq:
        if count < test * n:
            test_cells.add(c)
        elif count < (test + val) * n:
            val_cells.add(c)
        else:
            break
        count += sizes[c]
    te = np.where(np.isin(cells, list(test_cells)))[0]
    va = np.where(np.isin(cells, list(val_cells)))[0]
    tr = np.setdiff1d(np.arange(n), np.concatenate([te, va]))
    return tr, va, te, cells


def band_stats(X, idx, chunk=2000):
    """Per-band mean/std over the training patches (streamed from the memmap)."""
    s = np.zeros(13)
    ss = np.zeros(13)
    cnt = 0
    for i in range(0, len(idx), chunk):
        b = X[np.sort(idx[i:i + chunk])].astype(np.float64)
        s += b.sum((0, 2, 3))
        ss += (b ** 2).sum((0, 2, 3))
        cnt += b.shape[0] * 64 * 64
    mu = s / cnt
    return mu.astype(np.float32), np.sqrt(ss / cnt - mu ** 2).astype(np.float32)


def handcrafted(X, idx, chunk=1000):
    """Classic remote-sensing features: per-band mean, std, 10/90th percentiles + NDVI/NDWI stats."""
    feats = []
    for i in range(0, len(idx), chunk):
        sel = idx[i:i + chunk]
        order = np.argsort(sel)
        b = X[sel[order]].astype(np.float32)
        b = b[np.argsort(order)]
        nir, red, green, swir = b[:, NIR], b[:, RED], b[:, 2], b[:, 11]
        ndvi = (nir - red) / (nir + red + 1e-6)
        ndwi = (green - nir) / (green + nir + 1e-6)
        ndbi = (swir - nir) / (swir + nir + 1e-6)
        f = [b.mean((2, 3)), b.std((2, 3)), np.percentile(b, 10, axis=(2, 3)), np.percentile(b, 90, axis=(2, 3))]
        for idx_img in (ndvi, ndwi, ndbi):
            f.append(np.stack([idx_img.mean((1, 2)), idx_img.std((1, 2)),
                               np.percentile(idx_img, 10, axis=(1, 2)), np.percentile(idx_img, 90, axis=(1, 2))], 1))
        feats.append(np.concatenate(f, 1))
    return np.concatenate(feats)
