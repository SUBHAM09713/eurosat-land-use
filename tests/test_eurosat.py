import numpy as np
import torch

from src.data import handcrafted, random_split, spatial_split
from src.model import Patches, resnet18


def test_random_split_partitions():
    tr, va, te = random_split(1000)
    allidx = np.concatenate([tr, va, te])
    assert len(np.unique(allidx)) == 1000 and len(te) == 200 and len(va) == 100


def test_spatial_split_keeps_cells_apart():
    rng = np.random.default_rng(0)
    lon, lat = rng.uniform(0, 10, 3000), rng.uniform(40, 50, 3000)
    y = rng.integers(0, 10, 3000)
    tr, va, te, cells = spatial_split(lon, lat, y)
    assert not set(cells[tr]) & set(cells[te]) and not set(cells[va]) & set(cells[te])
    assert 0.15 < len(te) / 3000 < 0.3
    assert len(np.unique(np.concatenate([tr, va, te]))) == 3000


def test_handcrafted_shape_and_order():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 4000, size=(50, 13, 64, 64)).astype(np.uint16)
    idx = np.array([7, 3, 40, 1])
    f = handcrafted(X, idx, chunk=3)
    assert f.shape == (4, 13 * 4 + 3 * 4)
    assert np.allclose(f[0, :13], X[7].mean((1, 2)), rtol=1e-4)     # rows stay in the order asked for


def test_resnet_13_bands_and_patches():
    m = resnet18(13, pretrained=False).eval()
    assert m(torch.randn(2, 13, 64, 64)).shape == (2, 10)
    X = np.ones((5, 13, 64, 64), np.uint16) * 100
    ds = Patches(X, np.arange(5) % 10, [0, 2], [3, 2, 1], np.full(13, 100.0, np.float32), np.ones(13, np.float32), augment=True)
    x, label = ds[1]
    assert x.shape == (3, 64, 64) and torch.allclose(x, torch.zeros_like(x)) and label == 2
