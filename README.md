# Timing-aware resampling (TAR)

Code, notebooks and result tables for the paper

> **Timing-aware resampling: aligned training pairs for deep restoration networks from irregularly timed high-frame-rate video**
> Abdullah Al Shafi and Sumaiya Rahim Suma (manuscript under review).
> An earlier version is available as arXiv:[2610.05298](https://doi.org/10.48550/arXiv.2610.05298).

Deep deblurring networks are commonly trained on pairs synthesised from 240 fps video: consecutive frames are averaged into a blurred input and the middle frame becomes the sharp label. Consumer phones can silently record such video at a lower rate; the dropped instants are visible only in the container's timing tables (`stts`, `ctts`). Averaging the recorded frames as if consecutive then moves the label away from the centre of its blur, and a network trained with the L2 loss learns a blurred target.

TAR reads each frame's presentation time from the container, places the frames on the nominal slot grid, synthesises the dropped instants at their container times with RAFT flow and time-conditioned warping, averages all slots of the exposure and labels the frame at its centre. It needs no training.

![Pipeline](figures/pipeline_preview.png)

## Installation

```bash
git clone https://github.com/C-loud-Nine/Highfps_GT_Synthesis.git
cd Highfps_GT_Synthesis
pip install -r requirements.txt     # Python 3.9+; ffmpeg must be on the PATH
```

## Quick start

**1. Check whether a clip dropped frames** (reads the container only, milliseconds per clip; needs only numpy):

```bash
python scripts/check_timing.py CLIP.MOV --window 25
python scripts/check_timing.py /path/to/clips --csv timing.csv
```

The report gives the effective frame rate, the share of held (double-length) intervals and whether the timing is uniform.

**2. Build training pairs with TAR:**

```bash
python scripts/make_pairs.py CLIP.MOV --out pairs/ --span 24 --every 48 --crop 384 --conventional
```

For every window that starts and ends on a recorded frame, this writes the TAR pair (`*_blur.png`, `*_sharp.png`) and, with `--conventional`, the conventional pair for comparison, plus `pairs.csv` with the number of recorded and synthesised instants. RAFT-Large weights are downloaded by torchvision on first use; a GPU is recommended.

**3. Python API:**

```python
from tar import frame_times, tar_pair, conventional_pair
from tar.interp import Interpolator

slots = frame_times("CLIP.MOV")["slot"]          # slot index of every frame on the 240 fps grid
interp = Interpolator()                          # RAFT-Large on GPU if available
blur, sharp, n_synth = tar_pair(frames, rel_slots, interp, span=24)   # frames/rel_slots: one exposure window
```

## Reproducing the paper

All experiments were run on a single Kaggle T4 GPU with the public footage dataset:

> A. A. Shafi, *iPhone_Highfps_Footage* [dataset], Kaggle, 2026. https://doi.org/10.34740/KAGGLE/DSV/21059263

Each notebook needs nothing to set: attach the dataset, choose GPU T4 with Internet on, and run. Long runs save their state and resume when a new version is started with the previous version's output attached.

| Notebook | What it runs | Paper |
|---|---|---|
| `notebooks/1_timestamp_validation_and_320px_experiments.ipynb` | Container timing of all clips, validation of container timestamps against image content, NAFNet experiments at 320 px | Figs. 4, 5; Table 4 (320 px); Fig. 10 (c) |
| `notebooks/2_main_experiments_160px_two_devices.ipynb` | Pair building, pair fidelity, all methods with NAFNet and U-Net over three seeds, iPhone 13 Pro Max hold patterns, output sharpness | Tables 2, 3, 5, B.1; Figs. 6 to 10 |
| `notebooks/3_ablation_seeds_and_NAFNet64.ipynb` | Fresh rebuild of the pairs, ablation over three seeds, NAFNet width 64 (also trains an FDL-loss variant) | Table 4 (160 px); Section 6.7 |

The outputs of these runs are in `results/`:

| Folder | Contents |
|---|---|
| `results/run1_320px/` | Timing per clip, timestamp validation, 320 px runs, paired statistics, blur-length quartiles |
| `results/run2_160px_main/` | Runs, paired statistics, per-image PSNR, pair fidelity, sharpness, second-device results, qualitative examples |
| `results/run3_160px_ablation/` | Ablation runs over three seeds, NAFNet-64, reproducibility against run 2 |

`python figures/make_figures.py` regenerates Figures 2 to 10 from these tables into `figures/out/`; Figure 1 is `figures/pipeline/fig_pipeline.tex` (compile with pdflatex).

## Repository layout

```
tar/                 timing-aware resampling package
  container.py       MP4/QuickTime box parser: stts, ctts (signed), timescale, edit lists
  timing.py          presentation times and slot grid of every frame
  interp.py          RAFT flow, time-conditioned warping, ffmpeg frame decoding
  pairs.py           conventional and TAR pairs, hold patterns for hold-replay
scripts/             check_timing.py (screening tool), make_pairs.py (pair builder)
notebooks/           the three Kaggle notebooks behind every number in the paper
results/             their output tables
figures/             figure scripts and the pipeline figure source
```

## Citation

```bibtex
@article{shafi2026tar,
  title   = {Timing-aware resampling: aligned training pairs for deep restoration networks
             from irregularly timed high-frame-rate video},
  author  = {Shafi, Abdullah Al and Suma, Sumaiya Rahim},
  journal = {Manuscript under review},
  year    = {2026}
}
```

## License

MIT, see `LICENSE`. The footage is distributed separately under the terms of its Kaggle dataset page.
