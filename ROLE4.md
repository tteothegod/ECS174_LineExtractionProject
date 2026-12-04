# Role 4: Demo and report figures

Role 4 maintains the interactive Canny/U-Net demo and creates comparison
figures for the report. Use the shared setup in `SETUP.md` before running in
Colab. For Streamlit deployment, the full-resolution checkpoint
`checkpoints/unet_full_best.pt` was added to the repository with the model
owner's permission. The demo uses the full-resolution model, and the U-Net
loader finds this checkpoint in the repository automatically. Set
`UNET_CKPT_DIR` only if you store it somewhere else.

## Interactive demo

Run from the repository root:

```bash
streamlit run demo.py
```

Upload a PNG or JPEG. The app resizes inputs to 512 x 512 when needed and shows
the input beside the Canny and U-Net predictions. Predicted lines are shown
black on white; U-Net is displayed as grayscale confidence.

## Report figures

Generate prediction PNGs in Colab for both methods at the same resolution:

```bash
python evaluate.py --method canny --resolution full
python evaluate.py --method unet --resolution full
```

Evaluation saves the first 50 test predictions under `outputs/` by default.
Create a comparison figure for the first image or several:

```bash
python make_figures.py --resolution full
python make_figures.py --resolution full --count 10
```

For the purposes of our project, and formatting our figures folder, we will use the following commands to generate figures for each resolution:
```bash
python3 make_figures.py --resolution full --count 50 --figures-dir figures/full
python3 make_figures.py --resolution half --count 50 --figures-dir figures/half
python3 make_figures.py --resolution quarter --count 50 --figures-dir figures/quarter
```

To select particular images, pass IDs that have saved predictions for both
methods, for example:

```bash
python make_figures.py --resolution full --ids val/10023
```

Replace the example ID with one present in both
`outputs/canny/<resolution>/` and `outputs/unet/<resolution>/`. If necessary,
rerun evaluation for both methods using the matching `--split` and a larger
`--save-n`. Figures are saved under `figures/`; the script reports an error
instead of creating a figure when a prediction is missing or has the wrong
dimensions.

Use the six method/resolution rows in `results.csv` for the report table.
Compare `ms_per_image` only when both methods were timed on the same Colab GPU.
