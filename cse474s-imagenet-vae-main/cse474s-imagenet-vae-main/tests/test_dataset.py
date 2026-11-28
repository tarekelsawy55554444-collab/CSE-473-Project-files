# اختبارات الداتا و preprocess: الأعداد، الـ labels، عدم التداخل بين الـ splits، ومعالجة أنواع الصور المختلفة
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from build_subset import CLASSES, preprocess

DATA = os.environ.get("T13_NPZ", "/kaggle/working/t13_subset.npz")


@pytest.fixture(scope="module")
def d():
    return dict(np.load(DATA))


def test_split_sizes_and_shapes(d):
    assert d["X_train"].shape == (11700, 64, 64, 3)
    assert d["X_val"].shape == (1300, 64, 64, 3)
    assert d["X_test"].shape == (500, 64, 64, 3)
    for k in ["X_train", "X_val", "X_test"]:
        assert d[k].dtype == np.uint8


def test_labels_balanced(d):
    assert set(np.unique(d["y_train"])) == set(range(10))
    assert (np.bincount(d["y_train"]) == 1170).all()
    assert (np.bincount(d["y_val"]) == 130).all()
    assert (np.bincount(d["y_test"]) == 50).all()


def test_train_val_disjoint_and_complete(d):
    tr, va = set(d["train_idx"]), set(d["val_idx"])
    assert len(tr & va) == 0
    assert len(tr | va) == 13000


def test_no_test_leakage(d):
    train_files = {str(n).split("/")[1] for n in d["names"]}
    assert len(train_files & {str(n) for n in d["test_names"]}) == 0


def test_no_duplicate_names(d):
    assert len(set(d["names"])) == len(d["names"])
    assert len(set(d["test_names"])) == len(d["test_names"])


def test_labels_match_folders(d):
    names = d["names"]
    for idx_key, y_key in [("train_idx", "y_train"), ("val_idx", "y_val")]:
        for i, label in zip(d[idx_key], d[y_key]):
            assert CLASSES[str(names[i]).split("/")[0]] == label


@pytest.mark.parametrize("mode", ["L", "RGB", "CMYK", "P", "RGBA"])
@pytest.mark.parametrize("size", [(500, 375), (300, 640)])
def test_preprocess_output(mode, size):
    out = preprocess(Image.new(mode, size))
    assert out.shape == (64, 64, 3)
    assert out.dtype == np.uint8


def test_preprocess_deterministic():
    img = Image.effect_noise((200, 120), 50).convert("RGB")
    assert np.array_equal(preprocess(img), preprocess(img))


def test_preprocess_center_crop():
    img = Image.new("RGB", (200, 100))
    img.paste((255, 0, 0), (0, 0, 50, 100))
    img.paste((0, 255, 0), (50, 0, 150, 100))
    img.paste((0, 0, 255), (150, 0, 200, 100))
    out = preprocess(img)
    assert out[:, :, 1].min() == 255
    assert out[:, :, 0].max() == 0
    assert out[:, :, 2].max() == 0
