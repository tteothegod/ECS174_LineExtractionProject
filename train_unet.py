"""Role 3: train the U-Net, one model per resolution.

    python train_unet.py --resolution half              # one resolution
    python train_unet.py --resolution all               # half, quarter, then full
    python train_unet.py --resolution half --epochs 1 --limit-train 64 --limit-val 16   # quick try

What happens for each resolution:
  * training pairs come from Role 2's CropDataset on splits["train"]
    (shrink to the resolution, random 256 or 128 crop, flip, color jitter)
  * loss = BCE + Dice (methods/unet.py), Adam optimizer
  * after every epoch: loss and Dice on splits["val"] (whole shrunk images,
    no augmentation, threshold 0.5)
  * the epoch with the best validation Dice is saved as unet_<res>_best.pt
    (early stopping: training stops when validation Dice has not improved
    for --patience epochs, Lecture 7 slide 74)
  * unet_<res>_last.pt is saved every epoch, so a run that was cut off
    (Colab disconnect) continues where it stopped when started again
  * unet_<res>_log.csv has one row per epoch (for the training-curve figure)
splits["test"] is never used here.
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from crop_sampler import CropDataset
from data import RESOLUTIONS, load_splits
from methods.unet import (UNet, bce_dice_loss, checkpoint_dir, checkpoint_path,
                          count_parameters, get_device)

# Train the two small resolutions first: they are the backup plan if time runs out.
ORDER = ["half", "quarter", "full"]
LOG_FIELDS = ["epoch", "train_loss", "val_loss", "val_dice", "best_val_dice",
              "lr", "minutes", "train_images"]


def batch_dice(logits, target, threshold=0.5):
    """Per-image hard Dice at a fixed threshold (for choosing the best epoch)."""
    pred = (torch.sigmoid(logits) >= threshold).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total))
    return dice.cpu().numpy()


@torch.no_grad()
def validate(model, loader, device, use_amp):
    model.eval()
    losses, dices = [], []
    for image, mask in loader:
        image, mask = image.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(image)
        logits = logits.float()
        losses.append(bce_dice_loss(logits, mask).item() * len(image))
        dices.extend(batch_dice(logits, mask))
    model.train()
    return sum(losses) / len(dices), float(np.mean(dices))


def train_one_resolution(res, args, device):
    splits = load_splits()
    train_ids = splits["train"][:args.limit_train] if args.limit_train else splits["train"]
    val_ids = splits["val"][:args.limit_val] if args.limit_val else splits["val"]
    ckpt_dir = args.ckpt_dir or checkpoint_dir()
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = checkpoint_path(res, "best", ckpt_dir)
    last_path = checkpoint_path(res, "last", ckpt_dir)
    log_path = os.path.join(ckpt_dir, "unet_%s_log.csv" % res)

    train_dl = DataLoader(CropDataset(train_ids, res), batch_size=args.batch_size, shuffle=True,
                          num_workers=args.num_workers, pin_memory=device.type == "cuda",
                          drop_last=len(train_ids) >= args.batch_size,
                          persistent_workers=args.num_workers > 0)
    val_bs = max(1, args.batch_size // (4 if res == "full" else 1))   # whole 512 images are 4x bigger
    val_dl = DataLoader(CropDataset(val_ids, res, augment=False), batch_size=val_bs, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")

    torch.manual_seed(174)
    model = UNet(base=args.base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch, best_dice, stale = 1, -1.0, 0
    if os.path.exists(last_path) and not args.restart:
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best_dice, stale = ckpt["epoch"] + 1, ckpt["best_dice"], ckpt["stale"]
        print("resuming %s from epoch %d (best val Dice so far %.4f)" % (res, ckpt["epoch"], best_dice))
        if stale >= args.patience or ckpt["epoch"] >= args.epochs:
            print("%s is already finished; delete %s or use --restart to train again" % (res, last_path))
            return best_dice
    elif os.path.exists(log_path):
        os.remove(log_path)

    print("== U-Net @ %s (%d px): %d train / %d val images, crops %s, batch %d, %.2fM parameters, %s%s"
          % (res, RESOLUTIONS[res], len(train_ids), len(val_ids),
             tuple(train_dl.dataset[0][0].shape[1:]), args.batch_size,
             count_parameters(model) / 1e6, device, " + mixed precision" if use_amp else ""))
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        running, seen = 0.0, 0
        for step, (image, mask) in enumerate(train_dl, 1):
            image, mask = image.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(image)
            loss = bce_dice_loss(logits.float(), mask)   # loss in float32 (Dice sums are large)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(image)
            seen += len(image)
            if step % args.print_every == 0:
                print("  epoch %d  step %d/%d  loss %.4f  (%.0f s)"
                      % (epoch, step, len(train_dl), running / seen, time.time() - t0))
        train_loss = running / seen
        val_loss, val_dice = validate(model, val_dl, device, use_amp)

        improved = val_dice > best_dice
        if improved:
            best_dice, stale = val_dice, 0
            torch.save({"model": model.state_dict(), "base": args.base, "depth": 4,
                        "resolution": res, "epoch": epoch, "val_dice": val_dice}, best_path)
        else:
            stale += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_dice": best_dice,
                    "stale": stale, "base": args.base, "depth": 4}, last_path)

        minutes = (time.time() - t0) / 60
        new_log = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new_log:
                writer.writeheader()
            writer.writerow({"epoch": epoch, "train_loss": round(train_loss, 5),
                             "val_loss": round(val_loss, 5), "val_dice": round(val_dice, 5),
                             "best_val_dice": round(best_dice, 5), "lr": args.lr,
                             "minutes": round(minutes, 2), "train_images": len(train_ids)})
        print("epoch %2d/%d  train loss %.4f  val loss %.4f  val Dice %.4f%s  (%.1f min)"
              % (epoch, args.epochs, train_loss, val_loss, val_dice,
                 "  <- best, saved" if improved else "  (no improvement for %d)" % stale, minutes))

        if stale >= args.patience:
            print("early stopping: no improvement for %d epochs" % args.patience)
            break
        if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
            print("time budget of %d minutes reached; stopping (run again to continue)" % args.max_minutes)
            break
    print("done %s: best val Dice %.4f -> %s" % (res, best_dice, best_path))
    return best_dice


def main():
    p = argparse.ArgumentParser(description="Train the U-Net (Role 3).")
    p.add_argument("--resolution", default="all", choices=list(RESOLUTIONS) + ["all"])
    p.add_argument("--epochs", type=int, default=15, help="maximum epochs per resolution")
    p.add_argument("--patience", type=int, default=4, help="early stopping patience (epochs)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=32, help="U-Net base width (16 or 32)")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--max-minutes", type=float, default=None, help="time budget per resolution")
    p.add_argument("--limit-train", type=int, default=None, help="only the first N training images")
    p.add_argument("--limit-val", type=int, default=None, help="only the first N validation images")
    p.add_argument("--ckpt-dir", default=None, help="default: $UNET_CKPT_DIR or the shared Drive folder")
    p.add_argument("--restart", action="store_true", help="ignore an existing _last.pt and start over")
    p.add_argument("--no-amp", action="store_true", help="turn off mixed precision on the GPU")
    p.add_argument("--print-every", type=int, default=200)
    args = p.parse_args()

    device = get_device()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    else:
        print("WARNING: no GPU found, training will be very slow (Colab: Runtime -> Change runtime type -> T4 GPU)")
    resolutions = ORDER if args.resolution == "all" else [args.resolution]
    results = {res: train_one_resolution(res, args, device) for res in resolutions}
    print("best validation Dice:", ", ".join("%s %.4f" % kv for kv in results.items()))


if __name__ == "__main__":
    main()
