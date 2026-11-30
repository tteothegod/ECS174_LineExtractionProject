# Role 3: U-Net model

The learned method. It plugs into Role 1's `evaluate.py` like Canny does: one
`predict(image, resolution)` in `methods/unet.py`. One model is trained per
resolution, from scratch, on Role 2's crop sampler.

## Files

| File | What it does |
| --- | --- |
| `methods/unet.py` | The U-Net, the BCE + Dice loss, checkpoint loading and `predict(image, resolution)`. `python methods/unet.py` runs a self-check (no data needed). |
| `train_unet.py` | Trains one model per resolution with `CropDataset`, keeps the best epoch on validation, can resume after a disconnect. |
| `notebooks/role3_train_unet.ipynb` | Colab notebook that runs everything: setup, smoke test, training at all 3 resolutions, training curves, visual check, quick `evaluate.py` test. |

## Model

* U-Net (Ronneberger et al. 2015), smaller: base width 32, 4 down / 4 up steps.
  Channels 32, 64, 128, 256, bottleneck 512. **7.76 million parameters.**
* Each step: two 3x3 conv + batch norm + ReLU. Down: 2x2 max pool. Up: 2x2
  transposed conv, then the skip connection from the encoder level of the same
  size is concatenated.
* Output: 1x1 conv -> one logit per pixel; `predict()` applies the sigmoid.
* Input height and width must be multiples of 16 (512, 256 and 128 are);
  `predict()` pads other sizes and crops the result back.
* Trained from scratch: no pretrained weights.

## Training

| Setting | Value |
| --- | --- |
| Data | `CropDataset(splits["train"], res)`: 12,802 images, random crop + flip + color jitter (Role 2) |
| Crops | full: 256 x 256 crops of the 512 image; half: whole 256 image; quarter: whole 128 image |
| Validation | `CropDataset(splits["val"], res, augment=False)`: 1,422 whole shrunk images, no augmentation |
| Loss | BCE (with logits) + soft Dice (1 - Dice on probabilities) |
| Optimizer | Adam, learning rate 0.001, batch 16 |
| Epochs | up to 15; early stopping after 4 epochs without a better validation Dice |
| Checkpoint kept | the epoch with the best validation Dice (threshold 0.5) |
| Mixed precision | on GPU (loss computed in float32) |
| Seed | 174 (model initialization) |

`splits["test"]` is never used in training.

```bash
python train_unet.py --resolution half                 # one resolution
python train_unet.py --resolution all                  # half, quarter, full
python train_unet.py --resolution half --epochs 1 --limit-train 64 --limit-val 16 --ckpt-dir /tmp/smoke   # quick try
```

If a run stops (Colab disconnect, `--max-minutes`), running the same command
again continues from the last finished epoch. `--restart` starts over.

## Checkpoints

Saved to the shared Drive folder `ECS174_LineExtractionProject/checkpoints/`
(or `$UNET_CKPT_DIR`), not GitHub (`*.pt` is in `.gitignore`):

| File | What |
| --- | --- |
| `unet_<res>_best.pt` | the model `predict()` uses (best validation Dice) |
| `unet_<res>_last.pt` | latest epoch + optimizer, only for resuming |
| `unet_<res>_log.csv` | one row per epoch: train loss, val loss, val Dice, minutes |
| `unet_training_curves.png` | made by the notebook from the logs |

## For Role 1 (evaluation)

`predict()` follows the contract in ROLE1.md: the input is already shrunk, the
output is a probability map in [0, 1] with the same height and width, no
resizing and no threshold inside. `IS_BINARY` is not set, so `evaluate.py`
picks the threshold on validation images. Each checkpoint is loaded once and
cached; on the GPU `predict()` calls `torch.cuda.synchronize()` before
returning, so `ms_per_image` is real.

```bash
# Drive mounted, ANIME_DATA_ROOT set as in ROLE1.md
python evaluate.py --method unet --resolution all
```

The checkpoints are found automatically in the shared Drive folder. If they are
somewhere else: `%env UNET_CKPT_DIR=/path/to/folder`.

## For Role 4 (demo, figures)

```python
import methods.unet as unet
prob = unet.predict(color_np, resolution="full")   # 512 x 512 float, 1 = line
mask = prob >= threshold                          # threshold from results.csv (unet, full)
```

In `demo.py` the two commented U-Net lines can be uncommented; `st.image(prob)`
shows the probability map, or threshold it first for a clean black/white mask.
The model runs on CPU too (slower, a few hundred ms per 512 image). After
`evaluate.py`, the predicted masks for the first 50 test images are in
`outputs/unet/<res>/` as for Canny.

## Results

Filled in after training (validation Dice from `unet_<res>_log.csv`; the test
scores are the `unet` rows in `results.csv`).

| Resolution | epochs trained | best val Dice | minutes / epoch |
| --- | --- | --- | --- |
| full (512) | | | |
| half (256) | | | |
| quarter (128) | | | |
