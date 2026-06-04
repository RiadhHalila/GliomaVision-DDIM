# GliomaSeg — DDPM/DDIM Brain Tumor Segmentation

A diffusion-based medical image segmentation pipeline for glioma detection on BraTS2020 MRI data. Built around Denoising Diffusion Probabilistic/Implicit Models (Wolleb et al., 2021), running on a single RTX 4050 6GB GPU.

![Dashboard Screenshot](assets/screenshot.png)

---

## Overview

GliomaSeg treats segmentation as a conditional denoising problem: given four MRI modalities (T1, T1ce, T2, FLAIR) as conditioning signal, the model learns to iteratively denoise a noisy segmentation mask toward the ground truth. At inference, an ensemble of independently sampled masks is averaged to produce a final prediction with an associated uncertainty map.

Key results on BraTS2020 (2D slice-level):

| Metric | Value |
|--------|-------|
| Dice | **0.9236** |
| MSE | **0.00146** |
| Sampler | DDIM 100 steps |
| Ensemble | 3 members |

---

## Architecture

```
Input: (N, 5, 224, 224)  →  4 MRI modalities + 1 noisy segmentation mask
          ↓
    UNetModel (64 channels, 4 levels)
    channel_mult = (1, 2, 4, 4) → 224→112→56→28→14 px
    ResBlocks × 2 per level + FiLM time conditioning
    Gradient checkpointing (fits in 6GB VRAM)
          ↓
Output: (N, 1, 224, 224)  →  predicted noise
```

The time embedding (sinusoidal → MLP) is injected into every ResBlock via Feature-wise Linear Modulation (scale + shift), giving the network explicit knowledge of the noise level at each denoising step.

---

## Project Structure

```
.
├── config.py          # Configuration dataclasses + profiles (rtx4050 / debug / paper)
├── unet.py            # UNetModel: encoder, bottleneck, decoder, attention
├── train.py           # Training loop, EMA, cosine scheduler, TensorBoard logging
├── dataset.py         # BraTSDataset: NIfTI loading, z-score norm, augmentation
├── sample.py          # DDPM/DDIM samplers, ensemble, post-processing, metrics
├── visualizer.py      # Volume loading, slice extraction, overlay generation
├── app.py             # Streamlit dashboard
└── requirements.txt
```

---

## Setup

```bash
# Clone and create environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Expected data layout
data/
  training/
    BraTS20_Training_001/
      BraTS20_Training_001_t1.nii.gz
      BraTS20_Training_001_t1ce.nii.gz
      BraTS20_Training_001_t2.nii.gz
      BraTS20_Training_001_flair.nii.gz
      BraTS20_Training_001_seg.nii.gz
    ...
  testing/
    ...
```

---

## Training

```bash
# RTX 4050 profile (default — 6GB VRAM)
python train.py --epochs 300

# Resume from checkpoint
python train.py --epochs 300 --resume checkpoints/ckpt_step_0005000.pt

# Debug run (smaller model, 10 DDIM steps)
python train.py --profile debug --epochs 5

# Monitor training
.\start_tensorboard.bat          # Windows
tensorboard --logdir logs/tensorboard --port 6006
```

Training config (`rtx4050` profile):

| Parameter | Value |
|-----------|-------|
| Batch size | 2 |
| Learning rate | 1e-4 |
| Scheduler | Cosine noise schedule |
| Timesteps | 1000 |
| EMA decay | 0.9999 |
| Image size | 224 × 224 |
| Mixed precision | Disabled (GroupNorm32 + gradient checkpoint) |

---

## Inference

```bash
# Validation split (default 20%)
python sample.py \
  --checkpoint checkpoints/ckpt_step_0000900.pt \
  --mode val \
  --sampler ddim \
  --num_ensemble 3 \
  --dynamic_percentile 85

# Test set (no ground truth)
python sample.py \
  --checkpoint checkpoints/ckpt_step_0000900.pt \
  --mode test \
  --sampler ddim

# Outputs: results/inference/nifti/     → prediction + uncertainty NIfTI files
#          results/inference/visualizations/ → PNG grids
#          results/inference/summary.csv → Dice / IoU / HD95 per slice
```

The post-processing pipeline uses a dynamic threshold (top-k percentile of the probability map, calibrated to p=85) followed by morphological cleanup (connected component filtering + binary closing), which significantly improves boundary regularity over a fixed 0.5 threshold.

---

## Dashboard

```bash
streamlit run app.py
```

Upload the five `.nii.gz` files for a patient via the sidebar, navigate axial slices, then run the diffusion analysis. The dashboard shows:

- 2×2 multimodal grid (T1 / T1ce / T2 / FLAIR)
- 4-column result view: FLAIR · Ground Truth · Prediction · Uncertainty
- Metrics panel: tumor surface area, Dice, IoU, HD95
- Raw probability map and ensemble variance

---

## Design Choices

**Why diffusion for segmentation?**  
Framing segmentation as iterative denoising provides calibrated uncertainty estimates for free: running the sampler multiple times yields an ensemble whose variance directly reflects the model's confidence per pixel. This is clinically meaningful in a radiogenomics context — a precise tumor mask is a prerequisite for reliable IDH/MGMT feature extraction.

**Cosine vs linear schedule**  
The cosine noise schedule (Nichol & Dhariwal, 2021) avoids the sharp signal destruction at high-t that occurs with linear betas, leading to more stable gradients throughout training.

**EMA**  
Exponential Moving Average (decay = 0.9999) of model weights is applied at inference. The EMA model consistently outperforms the raw model in segmentation quality, particularly in low-data regimes.

**No AMP**  
Mixed precision is disabled. `GroupNorm32` (which casts internally to float32) combined with `use_reentrant=False` gradient checkpointing on PyTorch 2.x causes silent NaN gradients with AMP enabled. Gradient checkpointing alone saves ~30% VRAM, which is sufficient for a 6GB card.

---

## Metrics

All metrics are computed at the 2D slice level.

- **Dice** — primary segmentation metric; threshold applied after dynamic percentile thresholding
- **IoU** — intersection over union on binarized predictions
- **HD95** — 95th percentile Hausdorff distance (contour-level); computed via `scipy` directed Hausdorff

---

## References

- Wolleb et al., *Diffusion Models for Medical Anomaly Detection*, 2022
- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021
- Menze et al., *The Multimodal Brain Tumor Image Segmentation Benchmark (BraTS)*, IEEE TMI 2015

---

## License

Research use only. BraTS2020 data is subject to its own usage agreement.