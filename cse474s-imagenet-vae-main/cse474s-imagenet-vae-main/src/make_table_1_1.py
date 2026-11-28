# make_table_1_1.py: بيعيد بناء جدول 1.1 (أعداد الصور لكل كلاس وكل split والصور المحوّلة) من ملف الداتا والملفات الخام
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

from build_subset import CLASSES

NAMES = ["garter snake", "Boston bull", "miniature schnauzer", "kit fox", "snow leopard",
         "horse cart", "recreational vehicle", "sleeping bag", "turnstile", "agaric"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/input/competitions/imagenet-object-localization-challenge")
    ap.add_argument("--npz", default="t13_subset.npz")
    ap.add_argument("--out", default="table_1_1.csv")
    args = ap.parse_args()

    train_dir = os.path.join(args.root, "ILSVRC", "Data", "CLS-LOC", "train")
    val_dir = os.path.join(args.root, "ILSVRC", "Data", "CLS-LOC", "val")
    d = np.load(args.npz)

    conv_tv = np.zeros(10, dtype=int)
    for n in d["names"]:
        n = str(n)
        with Image.open(os.path.join(train_dir, n)) as im:
            if im.mode != "RGB":
                conv_tv[CLASSES[n.split("/")[0]]] += 1

    conv_te = np.zeros(10, dtype=int)
    for fname, label in zip(d["test_names"], d["y_test"]):
        with Image.open(os.path.join(val_dir, str(fname))) as im:
            if im.mode != "RGB":
                conv_te[label] += 1

    table = pd.DataFrame({
        "label": range(10), "wnid": list(CLASSES.keys()), "class": NAMES,
        "train": np.bincount(d["y_train"]), "val": np.bincount(d["y_val"]),
        "test": np.bincount(d["y_test"]),
        "converted_trainval": conv_tv, "converted_test": conv_te, "rejected": 0,
    })
    num_cols = ["train", "val", "test", "converted_trainval", "converted_test", "rejected"]
    total = {"label": "all", "wnid": "-", "class": "total"}
    total.update({c: int(table[c].sum()) for c in num_cols})
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    table.to_csv(args.out, index=False)
    print(table.to_string())


if __name__ == "__main__":
    main()
