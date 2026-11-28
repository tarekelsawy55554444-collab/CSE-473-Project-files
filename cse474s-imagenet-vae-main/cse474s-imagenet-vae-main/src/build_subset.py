# build_subset.py: بيبني dataset فريق T13 (صور 64x64 RGB) من ملفات ImageNet الخام ويحفظه في ملف npz واحد
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = {
    "n01735189": 0,  # garter snake
    "n02096585": 1,  # Boston bull
    "n02097047": 2,  # miniature schnauzer
    "n02119789": 3,  # kit fox
    "n02128757": 4,  # snow leopard
    "n03538406": 5,  # horse cart
    "n04065272": 6,  # recreational vehicle
    "n04235860": 7,  # sleeping bag
    "n04501370": 8,  # turnstile
    "n12998815": 9,  # agaric
}
SEED = 42
SIZE = 64
EXCLUDED = set()  # أسماء صور مسيئة بتتشال، بالشكل "wnid/filename" (فاضية لأننا ماشلناش حاجة)


def preprocess(img, size=SIZE):
    # center crop مربع بعد تحويل RGB ثم BILINEAR resize لـ 64x64
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    img = img.crop((left, top, left + s, top + s))
    img = img.resize((size, size), Image.BILINEAR)
    return np.array(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/kaggle/input/competitions/imagenet-object-localization-challenge")
    ap.add_argument("--out", default="t13_subset.npz")
    args = ap.parse_args()

    train_dir = os.path.join(args.root, "ILSVRC", "Data", "CLS-LOC", "train")
    val_dir = os.path.join(args.root, "ILSVRC", "Data", "CLS-LOC", "val")

    # 1) TRAIN+VAL: صور فولدرات الكلاسات العشرة بترتيب ثابت
    X_list, y_list, names = [], [], []
    for wnid, label in CLASSES.items():
        folder = os.path.join(train_dir, wnid)
        for f in sorted(os.listdir(folder)):
            name = f"{wnid}/{f}"
            if name in EXCLUDED:
                continue
            with Image.open(os.path.join(folder, f)) as im:
                X_list.append(preprocess(im))
            y_list.append(label)
            names.append(name)
    X, y = np.stack(X_list), np.array(y_list)

    # 2) TEST: صور الـ validation الرسمية بتاعة كلاساتنا من ملف الإجابات
    df = pd.read_csv(os.path.join(args.root, "LOC_val_solution.csv"))
    df["wnid"] = df["PredictionString"].str.split().str[0]
    test_df = df[df["wnid"].isin(CLASSES.keys())].sort_values("ImageId").reset_index(drop=True)
    Xt_list, yt_list, test_names = [], [], []
    for _, row in test_df.iterrows():
        fname = row["ImageId"] + ".JPEG"
        with Image.open(os.path.join(val_dir, fname)) as im:
            Xt_list.append(preprocess(im))
        yt_list.append(CLASSES[row["wnid"]])
        test_names.append(fname)
    X_test, y_test = np.stack(Xt_list), np.array(yt_list)

    # 3) تقسيم stratified: 10% من كل كلاس لـ VAL بـ seed ثابت
    train_idx, val_idx = train_test_split(
        np.arange(len(y)), test_size=0.10, stratify=y, random_state=SEED
    )
    train_idx, val_idx = np.sort(train_idx), np.sort(val_idx)

    # 4) حفظ كل حاجة في ملف واحد
    np.savez_compressed(
        args.out,
        X_train=X[train_idx], y_train=y[train_idx],
        X_val=X[val_idx], y_val=y[val_idx],
        X_test=X_test, y_test=y_test,
        train_idx=train_idx, val_idx=val_idx,
        names=np.array(names), test_names=np.array(test_names),
    )
    print("saved", args.out)
    print("train/val/test:", len(train_idx), len(val_idx), len(y_test))


if __name__ == "__main__":
    main()
