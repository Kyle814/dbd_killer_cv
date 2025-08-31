
#!/usr/bin/env python3


import os
import json
import random
import shutil
from pathlib import Path
from typing import Tuple, List
from urllib.request import urlretrieve
from zipfile import ZipFile, BadZipFile

import pandas as pd
from PIL import Image

try:
    from sklearn.model_selection import train_test_split
except Exception:
    train_test_split = None


CONFIG = {

    "DATA_DIR": r"./dbd_killer_img",                     
    "SOURCE_ZIP_URL": None,               
    "SOURCE_ZIP_PATH": None,            

 
    "OUTPUT_DIR": "./dbd_data",

   
    "SPLIT_RATIOS": (0.8, 0.1, 0.1),

    "SEED": 42,

    # Verify and drop corrupt/unreadable images
    "VERIFY_IMAGES": True,

    # OFFLINE augmentation: rotate train images by these degrees
    # Leave empty list [] to disable.
    "OFFLINE_ROTATE_DEGREES": [90, 180, 270],

    # Whether to expand canvas on rotation (True preserves all pixels, may change size)
    "ROTATE_EXPAND": True,
}

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}

def _is_image(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTS

def _discover_images(root_dir: Path) -> pd.DataFrame:
    rows = []
    for cls_dir in sorted([p for p in root_dir.iterdir() if p.is_dir()]):
        cls = cls_dir.name
        for img in cls_dir.rglob('*'):
            if img.is_file() and _is_image(img):
                rows.append((str(img.resolve()), cls))
    if not rows:
        raise RuntimeError(f"No images found under {root_dir}. Expect dbd_killer_img/<class>/*.jpg")
    return pd.DataFrame(rows, columns=["filepath", "class_name"])

def _verify_images(df: pd.DataFrame) -> pd.DataFrame:
    keep = []
    for fp, cls in df[['filepath','class_name']].itertuples(index=False):
        try:
            with Image.open(fp) as im:
                im.verify()
            keep.append((fp, cls))
        except Exception:
            print(f"[WARN] Skipping unreadable image: {fp}")
    return pd.DataFrame(keep, columns=['filepath','class_name'])

def _split_df(df: pd.DataFrame, splits: Tuple[float,float,float], seed: int):
    tr, va, te = splits
    assert abs((tr + va + te) - 1.0) < 1e-6, "SPLIT_RATIOS must sum to 1.0"

    classes = sorted(df['class_name'].unique().tolist())
    class_to_idx = {c:i for i,c in enumerate(classes)}
    df = df.copy()
    df['class_id'] = df['class_name'].map(class_to_idx)

    idx = df.index.values
    y = df['class_name'].values

    rng = random.Random(seed)
    try:
        if train_test_split is None:
            raise RuntimeError("scikit-learn not available")
        idx_train, idx_tmp, y_train, y_tmp = train_test_split(idx, y, test_size=(1.0 - tr),
                                                              random_state=seed, stratify=y)
        val_share = va / (va + te) if (va + te) > 0 else 0.0
        if (va + te) > 0:
            idx_val, idx_test, _, _ = train_test_split(idx_tmp, y_tmp, test_size=(1.0 - val_share),
                                                       random_state=seed, stratify=y_tmp)
        else:
            idx_val, idx_test = [], []
    except Exception as e:
        print(f"[WARN] Stratified split failed ({e}); falling back to per-class random split.")
        train_idx, val_idx, test_idx = [], [], []
        for cls, sub in df.groupby('class_name'):
            ids = sub.index.tolist()
            rng.shuffle(ids)
            n = len(ids)
            n_tr = int(round(n * tr)); n_va = int(round(n * va))
            n_te = n - n_tr - n_va
            train_idx.extend(ids[:n_tr])
            val_idx.extend(ids[n_tr:n_tr+n_va])
            test_idx.extend(ids[n_tr+n_va:])
        idx_train, idx_val, idx_test = train_idx, val_idx, test_idx

    df['split'] = 'train'
    df.loc[idx_val, 'split'] = 'val'
    df.loc[idx_test, 'split'] = 'test'
    return df, class_to_idx

def _copy_splits(df: pd.DataFrame, out_root: Path):
    base = out_root / 'splits'
    for split in ['train', 'val', 'test']:
        sub = df[df['split'] == split]
        # Ensure class directories exist
        for cls in sorted(df['class_name'].unique()):
            (base / split / cls).mkdir(parents=True, exist_ok=True)
        # Copy
        for _, row in sub.iterrows():
            src = Path(row['filepath'])
            dst = base / split / row['class_name'] / src.name
            if not dst.exists():
                shutil.copy2(src, dst)

def _offline_rotate_train(out_root: Path, degrees: List[int], expand: bool=True):
    if not degrees:
        return
    train_dir = out_root / 'splits' / 'train'
    count_new = 0
    for cls_dir in sorted([p for p in train_dir.iterdir() if p.is_dir()]):
        for img_path in cls_dir.glob('*'):
            if not img_path.is_file() or not _is_image(img_path):
                continue
            try:
                with Image.open(img_path) as im:
                    for deg in degrees:
                        out_name = f"{img_path.stem}_rot{deg}{img_path.suffix}"
                        out_path = cls_dir / out_name
                        if out_path.exists():
                            continue
                        im_rot = im.rotate(deg, expand=expand)
                        # ensure RGB
                        if im_rot.mode not in ('RGB','RGBA','L'):
                            im_rot = im_rot.convert('RGB')
                        im_rot.save(out_path)
                        count_new += 1
            except Exception as e:
                print(f"[WARN] Could not rotate {img_path}: {e}")
    print(f"[AUG] Created {count_new} rotated images in train/")

def _maybe_download_zip(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "dataset.zip"
    print(f"[INFO] Downloading: {url}")
    urlretrieve(url, zip_path)
    try:
        with ZipFile(zip_path, 'r') as zf:
            zf.extractall(out_dir)
    except BadZipFile:
        raise RuntimeError("Downloaded file is not a valid zip archive.")
    finally:
        try:
            zip_path.unlink(missing_ok=True)
        except Exception:
            pass
    
    cands = [p for p in out_dir.iterdir() if p.is_dir()]
    for c in cands:
        if c.name.lower() == 'dbd_killer_img':
            return c
    return cands[0] if cands else out_dir

def run():
    cfg = CONFIG
    out_dir = Path(cfg['OUTPUT_DIR']).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve source
    if cfg['DATA_DIR']:
        data_dir = Path(cfg['DATA_DIR']).resolve()
    elif cfg['SOURCE_ZIP_URL']:
        data_dir = _maybe_download_zip(cfg['SOURCE_ZIP_URL'], out_dir / 'raw_download')
    elif cfg['SOURCE_ZIP_PATH']:
        zip_path = Path(cfg['SOURCE_ZIP_PATH']).resolve()
        extract_dir = out_dir / 'raw_zip'
        extract_dir.mkdir(parents=True, exist_ok=True)
        with ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_dir)
        cands = [p for p in extract_dir.iterdir() if p.is_dir()]
        data_dir = None
        for c in cands:
            if c.name.lower() == 'dbd_killer_img':
                data_dir = c
                break
        if data_dir is None:
            data_dir = cands[0] if cands else extract_dir
    else:
        raise ValueError("Set one of DATA_DIR, SOURCE_ZIP_URL, or SOURCE_ZIP_PATH in CONFIG.")

    print(f"[INFO] Using data directory: {data_dir}")
    df = _discover_images(data_dir)
    if cfg['VERIFY_IMAGES']:
        df = _verify_images(df)

    df, class_to_idx = _split_df(df, cfg['SPLIT_RATIOS'], cfg['SEED'])

  
    labels_csv = out_dir / 'labels.csv'
    df.to_csv(labels_csv, index=False)
    with open(out_dir / 'class_to_idx.json', 'w', encoding='utf-8') as f:
        json.dump(class_to_idx, f, indent=2)

   
    _copy_splits(df, out_dir)

    
    _offline_rotate_train(out_dir, cfg['OFFLINE_ROTATE_DEGREES'], cfg['ROTATE_EXPAND'])

    
    rows = []
    splits_root = out_dir / 'splits'
    for split in ['train','val','test']:
        for cls in sorted(class_to_idx.keys()):
            cls_dir = splits_root / split / cls
            if not cls_dir.exists():
                continue
            for img in cls_dir.iterdir():
                if img.is_file() and _is_image(img):
                    rows.append((str(img.resolve()), cls, split, class_to_idx[cls]))
    final_df = pd.DataFrame(rows, columns=['filepath','class_name','split','class_id'])
    final_df.to_csv(labels_csv, index=False)

    
    summary = final_df.groupby(['split','class_name']).size().unstack(fill_value=0).sort_index(axis=1)
    print("\n[SUMMARY] Images per class by split (after augmentation):")
    try:
        print(summary.to_string())
    except Exception:
        print(summary)

    print(f"\n[INFO] Labels: {labels_csv}")
    print(f"[INFO] Class mapping: {out_dir / 'class_to_idx.json'}")
    print(f"[INFO] Splits root: {splits_root}")

if __name__ == "__main__":
    run()