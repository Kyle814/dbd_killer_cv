# train_vision_backbones_dbd.py
import os, json, math, random, time
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms, datasets, models
from PIL import Image

# =====================
# CONFIG (edit me)
# =====================
CONFIG = {
    "DATA_ROOT": "./dbd_data/splits",
    "OUTPUT_DIR": "./dbd_models",           # base dir; each model gets its own subfolder
    "MODELS": ["resnet18", "vit_b_16"],     # "resnet18","resnet50","vit_b_16","vit_b_32"
    "IMG_SIZE": 224,
    "BATCH_SIZE": 32,
    "EPOCHS": 20,
    "LR": 3e-4,
    "WEIGHT_DECAY": 1e-4,
    "LABEL_SMOOTHING": 0.1,
    "NUM_WORKERS": 4,
    "SEED": 42,
    "USE_AMP": True,
    "BALANCE_SAMPLER": True,
    "HFLIP_PROB": 0.0,
    "COLOR_JITTER": None,  # e.g., (0.1,0.1,0.1,0.05)
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class LetterboxToSquare:
    def __init__(self, size: int, fill=(0, 0, 0)):
        self.size = int(size); self.fill = fill
    def __call__(self, im: Image.Image) -> Image.Image:
        if im.mode not in ("RGB", "RGBA", "L"): im = im.convert("RGB")
        if im.mode != "RGB": im = im.convert("RGB")
        w, h = im.size
        if w == 0 or h == 0:
            return Image.new("RGB", (self.size, self.size), self.fill)
        scale = self.size / max(w, h)
        new_w = max(1, int(round(w * scale))); new_h = max(1, int(round(h * scale)))
        im_resized = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        left = (self.size - new_w) // 2; top = (self.size - new_h) // 2
        canvas.paste(im_resized, (left, top))
        return canvas


def make_transforms(cfg):
    t_train = []
    if cfg["HFLIP_PROB"] and cfg["HFLIP_PROB"] > 0:
        t_train.append(transforms.RandomHorizontalFlip(p=cfg["HFLIP_PROB"]))
    if cfg["COLOR_JITTER"]:
        b, c, s, h = cfg["COLOR_JITTER"]
        t_train.append(transforms.ColorJitter(b, c, s, h))
    t_train += [LetterboxToSquare(cfg["IMG_SIZE"]),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    t_eval = [LetterboxToSquare(cfg["IMG_SIZE"]),
              transforms.ToTensor(),
              transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t_train), transforms.Compose(t_eval)


def build_datasets(cfg):
    tr_tfms, ev_tfms = make_transforms(cfg)
    train_ds = datasets.ImageFolder(os.path.join(cfg["DATA_ROOT"], "train"), transform=tr_tfms)
    val_p = os.path.join(cfg["DATA_ROOT"], "val")
    test_p = os.path.join(cfg["DATA_ROOT"], "test")
    val_ds  = datasets.ImageFolder(val_p,  transform=ev_tfms) if os.path.isdir(val_p) else None
    test_ds = datasets.ImageFolder(test_p, transform=ev_tfms) if os.path.isdir(test_p) else None
    if val_ds and val_ds.classes != train_ds.classes:
        raise RuntimeError("Class mismatch between train and val.")
    if test_ds and test_ds.classes != train_ds.classes:
        raise RuntimeError("Class mismatch between train and test.")
    return train_ds, val_ds, test_ds


def build_loaders(cfg, train_ds, val_ds, test_ds):
    if cfg["BALANCE_SAMPLER"]:
        targets = [y for _, y in train_ds.samples]
        cnt = Counter(targets)
        weights = [1.0 / cnt[y] for y in targets]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=cfg["BATCH_SIZE"], sampler=sampler,
                                  num_workers=cfg["NUM_WORKERS"], pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=cfg["BATCH_SIZE"], shuffle=True,
                                  num_workers=cfg["NUM_WORKERS"], pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["BATCH_SIZE"], shuffle=False,
                            num_workers=cfg["NUM_WORKERS"], pin_memory=True) if val_ds else None
    test_loader = DataLoader(test_ds, batch_size=cfg["BATCH_SIZE"], shuffle=False,
                             num_workers=cfg["NUM_WORKERS"], pin_memory=True) if test_ds else None
    return train_loader, val_loader, test_loader


def build_model(model_name: str, num_classes: int):
    name = model_name.lower()
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, num_classes)
    elif name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, num_classes)
    elif name == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1
        model = models.vit_b_16(weights=weights)
        # ViT has classifier head at model.heads.head
        in_feats = model.heads.head.in_features
        model.heads.head = nn.Linear(in_feats, num_classes)
    elif name == "vit_b_32":
        weights = models.ViT_B_32_Weights.IMAGENET1K_V1
        model = models.vit_b_32(weights=weights)
        in_feats = model.heads.head.in_features
        model.heads.head = nn.Linear(in_feats, num_classes)
    else:
        raise ValueError(f"Unsupported MODEL '{model_name}'.")
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    per_cls_correct = defaultdict(int); per_cls_total = defaultdict(int)
    for imgs, targets in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(imgs)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.numel()
        for t, p in zip(targets.tolist(), preds.tolist()):
            per_cls_total[t] += 1
            if t == p: per_cls_correct[t] += 1
    acc = correct / max(1, total)
    return acc, per_cls_correct, per_cls_total


def save_checkpoint(path: Path, model, class_to_idx, cfg, epoch, best_acc, optimizer, scaler):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "class_to_idx": class_to_idx,
        "best_val_acc": best_acc,
        "config": cfg,
    }, str(path))


def train_one_model(model_name: str, base_cfg):
    cfg = dict(base_cfg)  # shallow copy
    out_dir = Path(cfg["OUTPUT_DIR"]) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n========== [{model_name}] on {device} ==========")

    train_ds, val_ds, test_ds = build_datasets(cfg)
    num_classes = len(train_ds.classes)
    print(f"[INFO] Classes ({num_classes}): {train_ds.classes}")

    train_loader, val_loader, test_loader = build_loaders(cfg, train_ds, val_ds, test_ds)

    model = build_model(model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["LABEL_SMOOTHING"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["EPOCHS"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["USE_AMP"])

    with open(out_dir / "class_to_idx.json", "w") as f:
        json.dump(train_ds.class_to_idx, f, indent=2)

    best_val = -1.0
    best_path = out_dir / "best.pt"

    for epoch in range(1, cfg["EPOCHS"] + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0; correct = 0; total = 0

        for imgs, targets in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg["USE_AMP"]):
                logits = model(imgs)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * targets.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.numel()

        train_loss = running_loss / max(1, total)
        train_acc = correct / max(1, total)

        val_acc = None
        if val_loader:
            val_acc, _, _ = evaluate(model, val_loader, device)
            if val_acc > best_val:
                best_val = val_acc
                save_checkpoint(best_path, model, train_ds.class_to_idx, cfg, epoch, best_val, optimizer, scaler)

        scheduler.step()
        dt = time.time() - t0
        msg = (f"[{model_name}][E{epoch:03d}] "
               f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} ")
        if val_acc is not None:
            msg += f"val_acc={val_acc:.4f} "
        msg += f"lr={scheduler.get_last_lr()[0]:.6f} time={dt:.1f}s"
        print(msg)

    # load best (if any) for final eval
    if (val_loader is not None) and best_path.exists():
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[INFO] Loaded best checkpoint with val_acc={ckpt.get('best_val_acc', 'N/A')}")

    # final eval
    if val_loader:
        val_acc, pc, pt = evaluate(model, val_loader, device)
        print(f"[FINAL][{model_name}] Val accuracy: {val_acc:.4f}")
        for idx, cls in enumerate(train_ds.classes):
            if pt[idx] > 0:
                print(f"  - {cls:20s}: {pc[idx]}/{pt[idx]} = {pc[idx]/pt[idx]:.3f}")
    if test_loader:
        test_acc, pc, pt = evaluate(model, test_loader, device)
        print(f"[FINAL][{model_name}] Test accuracy: {test_acc:.4f}")
        for idx, cls in enumerate(train_ds.classes):
            if pt[idx] > 0:
                print(f"  - {cls:20s}: {pc[idx]}/{pt[idx]} = {pc[idx]/pt[idx]:.3f}")

    save_checkpoint(out_dir / "last.pt", model, train_ds.class_to_idx, cfg,
                    epoch=cfg["EPOCHS"], best_acc=best_val, optimizer=optimizer, scaler=scaler)
    print(f"[SAVED][{model_name}] best={'exists' if best_path.exists() else 'none'}; last=ok")


def main():
    set_seed(CONFIG["SEED"])
    models_to_run = CONFIG["MODELS"]
    if isinstance(models_to_run, str):
        models_to_run = [models_to_run]
    for m in models_to_run:
        train_one_model(m, CONFIG)


if __name__ == "__main__":
    main()
