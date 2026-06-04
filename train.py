from __future__ import annotations

import argparse
import copy
import csv
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from config import Config, get_config_rtx4050, get_config_debug, get_config_paper
from dataset import BraTSDataset, build_dataloader
from unet import UNetModel, build_unet_from_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train")


# ===========================================================================
# SECTION 1 — SCHEDULERS DE BRUIT (BUG #6 CORRIGÉ)
# ===========================================================================

class LinearNoiseScheduler:
    """
    Calendrier de bruit linéaire DDPM (Ho et al. 2020).
    Conservé pour compatibilité / profil paper.
    """

    def __init__(
        self,
        T: int = 1000,
        beta_min: float = 1e-4,
        beta_max: float = 0.02,
        device: str = "cpu",
    ) -> None:
        self.T      = T
        self.device = device

        scale = 1000 / T
        betas = torch.linspace(
            scale * beta_min, scale * beta_max, T, dtype=torch.float64
        ).clamp(0, 0.999)

        self._build_from_betas(betas, device)

    def _build_from_betas(self, betas: torch.Tensor, device: str) -> None:
        alphas              = 1.0 - betas
        alphas_cumprod      = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([
            torch.tensor([1.0], dtype=torch.float64),
            alphas_cumprod[:-1],
        ])

        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_log_variance_clipped = torch.log(
            torch.cat([posterior_variance[1:2], posterior_variance[1:]])
        )

        def _f(t: torch.Tensor) -> torch.Tensor:
            return t.float().to(device)

        self.betas                          = _f(betas)
        self.alphas                         = _f(alphas)
        self.alphas_cumprod                 = _f(alphas_cumprod)
        self.alphas_cumprod_prev            = _f(alphas_cumprod_prev)
        self.sqrt_alphas_cumprod            = _f(torch.sqrt(alphas_cumprod))
        self.sqrt_one_minus_alphas_cumprod  = _f(torch.sqrt(1.0 - alphas_cumprod))
        self.sqrt_recip_alphas_cumprod      = _f(torch.sqrt(1.0 / alphas_cumprod))
        self.posterior_variance             = _f(posterior_variance)
        self.posterior_log_variance_clipped = _f(posterior_log_variance_clipped)
        self.posterior_mean_coef1 = _f(
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.posterior_mean_coef2 = _f(
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

    def _extract(self, arr: torch.Tensor, t: torch.Tensor, shape: tuple) -> torch.Tensor:
        out = arr[t]
        return out.reshape(t.shape[0], *([1] * (len(shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha_bar = self._extract(self.sqrt_alphas_cumprod,          t, x_start.shape)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alpha_bar * x_start + sqrt_one_minus * noise

    def snr(self, t: torch.Tensor) -> torch.Tensor:
        abar = self._extract(self.alphas_cumprod, t, (t.shape[0], 1))
        return abar / (1.0 - abar)


class CosineNoiseScheduler(LinearNoiseScheduler):

    def __init__(
        self,
        T: int = 1000,
        s: float = 0.008,    # décalage pour éviter β_0 trop petit
        device: str = "cpu",
    ) -> None:
        self.T      = T
        self.device = device

        steps = torch.arange(T + 1, dtype=torch.float64)
        # f(t) = cos²((t/T + s) / (1 + s) × π/2)
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        # ᾱ_t = f(t) / f(0)
        alphas_cumprod = f[1:] / f[0]
        alphas_cumprod = alphas_cumprod.clamp(1e-8, 1.0 - 1e-8)

        # β_t = 1 - ᾱ_t / ᾱ_{t-1}
        alphas_cumprod_prev_all = torch.cat([torch.tensor([1.0], dtype=torch.float64),
                                             alphas_cumprod[:-1]])
        betas = 1.0 - alphas_cumprod / alphas_cumprod_prev_all
        betas = betas.clamp(0.0, 0.999)

        self._build_from_betas(betas, device)


def build_scheduler(cfg: Config) -> LinearNoiseScheduler:
    T      = cfg.diffusion.timesteps
    device = cfg.hardware.device

    if cfg.diffusion.noise_schedule == "cosine":
        log.info("Scheduler : CosineNoiseScheduler (T=%d)", T)
        return CosineNoiseScheduler(T=T, device=device)
    else:
        log.info("Scheduler : LinearNoiseScheduler (T=%d)", T)
        return LinearNoiseScheduler(T=T, device=device)


# ===========================================================================
# SECTION 2 — EMA
# ===========================================================================

class EMAModel:
    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay  = decay
        self.shadow = {
            name: param.data.clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def step(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(
                param.data.float(), alpha=1.0 - self.decay
            )

    def apply_shadow(self, model: nn.Module) -> None:
        self._backup = {
            name: param.data.clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].to(param.device))

    def restore(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup = {}

    def state_dict(self) -> dict:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict) -> None:
        self.decay  = state["decay"]
        self.shadow = state["shadow"]


# ===========================================================================
# SECTION 3 — MÉTRIQUES
# ===========================================================================

def dice_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> float:
    pred_prob  = torch.sigmoid(pred)
    pred_bin   = (pred_prob > threshold).float()
    target_bin = (target > 0).float()
    intersection = (pred_bin * target_bin).sum(dim=(1, 2, 3))
    union        = pred_bin.sum(dim=(1, 2, 3)) + target_bin.sum(dim=(1, 2, 3))
    dice = torch.where(union > 0, 2.0 * intersection / union, torch.ones_like(intersection))
    return dice.mean().item()


# ===========================================================================
# SECTION 4 — CALCUL DE LOSS (BUG #5 CORRIGÉ)
# ===========================================================================

def compute_vlb_loss(
    model_out: torch.Tensor,
    x_start: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
    scheduler: LinearNoiseScheduler,
    noise: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B = x_start.shape[0]

    # Split : pred_noise (canal 0), log_variance (canal 1)
    pred_noise, log_var = torch.split(model_out, model_out.shape[1] // 2, dim=1)

    # ── MSE sur le bruit ────────────────────────────────────────────────────
    loss_mse = F.mse_loss(pred_noise, noise, reduction="none").mean(dim=(1, 2, 3))

    # ── KL divergence : q(x_{t-1}|x_t, x_0) vs p_theta(x_{t-1}|x_t) ───────
    # Moyenne postérieure vraie
    extract = scheduler._extract
    coef1 = extract(scheduler.posterior_mean_coef1, t, x_start.shape)
    coef2 = extract(scheduler.posterior_mean_coef2, t, x_start.shape)
    true_mean = coef1 * x_start + coef2 * x_t
    true_log_var = extract(scheduler.posterior_log_variance_clipped, t, x_start.shape)

    # Moyenne prédite par le modèle (via pred_noise → pred_x0 → mean)
    sqrt_recip = extract(scheduler.sqrt_recip_alphas_cumprod,     t, x_t.shape)
    sqrt_1m    = extract(scheduler.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
    pred_x0    = (x_t - sqrt_1m * pred_noise) * sqrt_recip
    pred_x0    = pred_x0.clamp(-1.0, 1.0)
    pred_mean  = coef1 * pred_x0 + coef2 * x_t

    # Variance apprise : interpolation dans [posterior_variance, beta_t]
    log_var_interp = log_var.clamp(-20, 20)

    # KL gaussienne : KL(q||p) = 0.5*(log(σ_p/σ_q) + (σ_q² + (μ_q-μ_p)²)/σ_p² - 1)
    kl = 0.5 * (
        -1.0
        + log_var_interp
        - true_log_var
        + torch.exp(true_log_var - log_var_interp)
        + ((true_mean - pred_mean) ** 2) * torch.exp(-log_var_interp)
    )
    loss_vb = kl.mean(dim=(1, 2, 3)) / math.log(2.0)  # nats → bits

    return loss_mse.mean(), loss_vb.mean()


# ===========================================================================
# SECTION 5 — LOGGING
# ===========================================================================

class TrainingLogger:
    def __init__(self, cfg: Config) -> None:
        self.cfg        = cfg
        self.log_cfg    = cfg.logging
        self._csv_path  = cfg.paths.logs / "metrics.csv"
        self._csv_file  = None
        self._csv_writer = None

        self.writer: Optional[SummaryWriter] = None
        if self.log_cfg.use_tensorboard:
            self.writer = SummaryWriter(
                log_dir=str(cfg.paths.tb_logs),
                flush_secs=self.log_cfg.flush_secs,
            )
            log.info("TensorBoard → tensorboard --logdir %s --port 6006", cfg.paths.tb_logs)

        if self.log_cfg.use_csv:
            cfg.paths.logs.mkdir(parents=True, exist_ok=True)
            self._csv_file   = open(self._csv_path, "a", newline="")
            self._csv_writer = csv.DictWriter(
                self._csv_file,
                fieldnames=["step", "loss_mse", "loss_vb", "loss_total",
                            "dice", "lr", "grad_norm", "elapsed_s"],
            )
            if self._csv_path.stat().st_size == 0:
                self._csv_writer.writeheader()

    def log_step(
        self,
        step: int,
        metrics: dict[str, float],
        images: Optional[dict[str, torch.Tensor]] = None,
    ) -> None:
        if self.writer is not None:
            for name, val in metrics.items():
                self.writer.add_scalar(name, val, step)

            if (
                images is not None
                and self.log_cfg.log_images
                and step % self.log_cfg.image_log_interval == 0
            ):
                for name, img in images.items():
                    img_n = self._normalize_for_tb(img)
                    self.writer.add_image(name, img_n, step)

        if self._csv_writer is not None:
            row = {
                "step":       step,
                "loss_mse":   metrics.get("loss/mse",   ""),
                "loss_vb":    metrics.get("loss/vb",     ""),
                "loss_total": metrics.get("loss/total",  ""),
                "dice":       metrics.get("dice/train",  ""),
                "lr":         metrics.get("lr",          ""),
                "grad_norm":  metrics.get("grad_norm",   ""),
                "elapsed_s":  metrics.get("elapsed_s",   ""),
            }
            self._csv_writer.writerow(row)
            self._csv_file.flush()

    def log_epoch(self, epoch: int, metrics: dict[str, float], elapsed: float) -> None:
        loss = metrics.get("loss/total", float("nan"))
        dice = metrics.get("dice/train", float("nan"))
        lr   = metrics.get("lr",         float("nan"))
        gn   = metrics.get("grad_norm",  float("nan"))
        log.info(
            "Époque %4d | loss=%.5f | dice=%.4f | lr=%.2e | grad_norm=%.3f | %.1fs",
            epoch, loss, dice, lr, gn, elapsed,
        )

    @staticmethod
    def _normalize_for_tb(img: torch.Tensor) -> torch.Tensor:
        mn, mx = img.min(), img.max()
        if mx - mn < 1e-8:
            return img.clamp(0, 1)
        return (img - mn) / (mx - mn)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
        if self._csv_file is not None:
            self._csv_file.close()


# ===========================================================================
# SECTION 6 — CHECKPOINTS
# ===========================================================================

class CheckpointManager:
    def __init__(self, ckpt_dir: Path, keep_last: int = 3) -> None:
        self.ckpt_dir  = Path(ckpt_dir)
        self.keep_last = keep_last
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self._saved: list[Path] = []

    def save(
        self,
        step: int,
        epoch: int,
        model: nn.Module,
        ema: EMAModel,
        optimizer: AdamW,
        scaler: GradScaler,
        best_dice: float,
        profile: str = "rtx4050",
    ) -> Path:
        ckpt_path = self.ckpt_dir / f"ckpt_step_{step:07d}.pt"
        torch.save(
            {
                "step":            step,
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "ema_state":       ema.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state":    scaler.state_dict(),
                "config_profile":  profile,
                "best_dice":       best_dice,
                "rng_state": {
                    "torch":  torch.get_rng_state(),
                    "cuda":   torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                    "numpy":  np.random.get_state(),
                    "python": random.getstate(),
                },
            },
            ckpt_path,
        )
        self._saved.append(ckpt_path)
        log.info("Checkpoint sauvegardé : %s", ckpt_path.name)

        while len(self._saved) > self.keep_last:
            old = self._saved.pop(0)
            if old.exists():
                old.unlink()
                log.debug("Checkpoint supprimé : %s", old.name)

        return ckpt_path

    def load(
        self,
        path: str | Path,
        model: nn.Module,
        ema: EMAModel,
        optimizer: AdamW,
        scaler: GradScaler,
        device: str,
    ) -> dict:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint introuvable : {path}")

        log.info("Reprise depuis : %s", path.name)
        ckpt = torch.load(path, map_location=device, weights_only=False)

        model.load_state_dict(ckpt["model_state"])
        ema.load_state_dict(ckpt["ema_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler.load_state_dict(ckpt["scaler_state"])

        if "rng_state" in ckpt:
            rng = ckpt["rng_state"]
            torch.set_rng_state(rng["torch"])
            if rng.get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state(rng["cuda"])
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])

        log.info(
            "Reprise au step=%d, époque=%d, best_dice=%.4f",
            ckpt["step"], ckpt.get("epoch", 0), ckpt.get("best_dice", 0.0),
        )
        return ckpt


# ===========================================================================
# SECTION 7 — SEED
# ===========================================================================

def set_global_seed(seed: int) -> None:
    if seed < 0:
        log.warning("seed=%d → entraînement non reproductible.", seed)
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False
    log.info("Seed global fixé : %d", seed)


# ===========================================================================
# SECTION 8 — BOUCLE D'ENTRAÎNEMENT
# ===========================================================================

class DiffusionTrainer:

    def __init__(self, cfg: Config, resume: Optional[str] = None) -> None:
        self.cfg     = cfg
        self.device  = cfg.hardware.device
        self.resume  = resume
        self.learn_sigma = cfg.diffusion.learn_sigma  # FIX BUG #1/#5

        set_global_seed(cfg.train.seed)

        # BUG #6 CORRIGÉ : scheduler instancié via factory
        self.scheduler = build_scheduler(cfg)

        log.info("Construction du DataLoader...")
        self.loader = build_dataloader(cfg, mode="train")

        log.info("Construction du U-Net...")
        self.model = build_unet_from_config(cfg).to(self.device)
        log.info("Paramètres : %.2fM", self.model.n_params_millions)
        # Vérification de cohérence out_channels
        expected_out = 2 if self.learn_sigma else 1
        assert self.model.out_channels == expected_out, (
            f"out_channels modèle={self.model.out_channels} "
            f"≠ attendu={expected_out} (learn_sigma={self.learn_sigma})"
        )

        ema_rates    = [float(r) for r in cfg.train.ema_rate.split(",")]
        self.ema     = EMAModel(self.model, decay=ema_rates[0])

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        self._use_amp = (self.device == "cuda" and cfg.hardware.mixed_precision)
        self.scaler   = GradScaler(enabled=self._use_amp)

        cfg.paths.make_dirs()
        self.logger   = TrainingLogger(cfg)
        self.ckpt_mgr = CheckpointManager(cfg.paths.checkpoints, keep_last=5)

        self.global_step = 0
        self.start_epoch = 0
        self.best_dice   = 0.0

        if resume:
            ckpt = self.ckpt_mgr.load(
                resume, self.model, self.ema, self.optimizer, self.scaler, self.device
            )
            self.global_step = ckpt["step"]
            self.start_epoch = ckpt.get("epoch", 0)
            self.best_dice   = ckpt.get("best_dice", 0.0)
        elif cfg.train.resume_checkpoint:
            ckpt = self.ckpt_mgr.load(
                cfg.train.resume_checkpoint, self.model, self.ema,
                self.optimizer, self.scaler, self.device,
            )
            self.global_step = ckpt["step"]
            self.start_epoch = ckpt.get("epoch", 0)
            self.best_dice   = ckpt.get("best_dice", 0.0)

        for w in cfg.validate():
            log.warning(w)

    # -----------------------------------------------------------------------
    # Calcul de la loss (BUG #5 CORRIGÉ)
    # -----------------------------------------------------------------------

    def _compute_loss(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Retourne (loss_total, loss_mse, loss_vb, noise).

       
        """
        N     = image.shape[0]
        image = image.to(self.device, non_blocking=True)
        label = label.to(self.device, non_blocking=True)

        t     = torch.randint(0, self.scheduler.T, (N,), device=self.device)
        noise = torch.randn_like(label)   # (N, 1, H, W)

        seg_t = self.scheduler.q_sample(label, t, noise)         # (N, 1, H, W)
        x_t   = torch.cat([image, seg_t], dim=1)                 # (N, 5, H, W)

        if self._use_amp:
            with autocast(device_type="cuda", enabled=True):
                model_out = self.model(x_t, t)                   # (N, 1 ou 2, H, W)
        else:
            model_out = self.model(x_t, t)

        if self.learn_sigma:
            # BUG #5 : loss VLB avec variance apprise
            loss_mse, loss_vb = compute_vlb_loss(
                model_out, label, seg_t, t, self.scheduler, noise
            )
            # λ=0.001 suivant Nichol & Dhariwal — la KL est régularisatrice
            loss_total = loss_mse + 0.001 * loss_vb
        else:
            # learn_sigma=False : sortie 1 canal, MSE pur propre
            pred_noise = model_out                                # (N, 1, H, W)
            loss_mse   = F.mse_loss(pred_noise, noise)
            loss_vb    = torch.tensor(0.0, device=self.device)
            loss_total = loss_mse

        return loss_total, loss_mse, loss_vb, noise

    # -----------------------------------------------------------------------
    # Step
    # -----------------------------------------------------------------------

    def _train_step(
        self,
        image: torch.Tensor,
        label: torch.Tensor,
    ) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        loss_total, loss_mse, loss_vb, _ = self._compute_loss(image, label)

        self.scaler.scale(loss_total).backward()
        self.scaler.unscale_(self.optimizer)
        grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        self.ema.step(self.model)

        return {
            "loss/total":  loss_total.item(),
            "loss/mse":    loss_mse.item(),
            "loss/vb":     loss_vb.item(),
            "grad_norm":   grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
            "loss_scale":  self.scaler.get_scale() if self._use_amp else 1.0,
        }

    # -----------------------------------------------------------------------
    # Boucle principale
    # -----------------------------------------------------------------------

    def train(self, num_epochs: int) -> None:
        log.info(
            "Début : %d époques, device=%s, schedule=%s, learn_sigma=%s",
            num_epochs, self.device,
            self.cfg.diffusion.noise_schedule,
            self.learn_sigma,
        )
        log.info("Steps/époque : %d | Total estimé : %d",
                 len(self.loader), num_epochs * len(self.loader))

        t_start_total = time.time()

        for epoch in range(self.start_epoch, num_epochs):
            t_epoch_start   = time.time()
            epoch_loss      = 0.0
            epoch_grad_norm = 0.0
            n_steps         = 0

            for batch_idx, (image, label) in enumerate(self.loader):
                t_step_start = time.time()

                step_metrics = self._train_step(image, label)
                epoch_loss      += step_metrics["loss/total"]
                epoch_grad_norm += step_metrics["grad_norm"]
                n_steps         += 1

                current_lr = self.optimizer.param_groups[0]["lr"]
                step_metrics["lr"]        = current_lr
                step_metrics["elapsed_s"] = time.time() - t_step_start

                if self.global_step % self.cfg.train.log_interval == 0:
                    images_tb: Optional[dict] = None
                    if (
                        self.cfg.logging.log_images
                        and self.global_step % self.cfg.logging.image_log_interval == 0
                    ):
                        images_tb = {
                            "images/flair_input":     image[0, 3:4].detach().cpu(),
                            "images/seg_groundtruth": label[0, :].detach().cpu(),
                        }
                    self.logger.log_step(self.global_step, step_metrics, images_tb)

                if (
                    self.global_step > 0
                    and self.global_step % self.cfg.train.save_interval == 0
                ):
                    self.ckpt_mgr.save(
                        step=self.global_step, epoch=epoch,
                        model=self.model, ema=self.ema,
                        optimizer=self.optimizer, scaler=self.scaler,
                        best_dice=self.best_dice,
                    )

                self.global_step += 1

                if self.cfg.train.lr_anneal_steps > 0:
                    frac   = min(self.global_step / self.cfg.train.lr_anneal_steps, 1.0)
                    new_lr = self.cfg.train.lr * (1.0 - frac)
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = max(new_lr, 1e-7)

            t_epoch = time.time() - t_epoch_start
            epoch_metrics = {
                "loss/total": epoch_loss / max(n_steps, 1),
                "loss/mse":   epoch_loss / max(n_steps, 1),
                "dice/train": 0.0,
                "lr":         self.optimizer.param_groups[0]["lr"],
                "grad_norm":  epoch_grad_norm / max(n_steps, 1),
            }
            self.logger.log_epoch(epoch, epoch_metrics, t_epoch)

            if self.logger.writer is not None:
                for name, val in epoch_metrics.items():
                    self.logger.writer.add_scalar(f"epoch/{name}", val, epoch)

        # Sauvegarde finale
        self.ckpt_mgr.save(
            step=self.global_step, epoch=num_epochs,
            model=self.model, ema=self.ema,
            optimizer=self.optimizer, scaler=self.scaler,
            best_dice=self.best_dice,
        )

        t_total = time.time() - t_start_total
        log.info(
            "Entraînement terminé : %d steps, %d époques, %.1fs (%.1f min)",
            self.global_step, num_epochs, t_total, t_total / 60,
        )
        self.logger.close()

    def vram_summary(self) -> str:
        if not torch.cuda.is_available():
            return "VRAM : N/A (pas de CUDA)"
        alloc = torch.cuda.memory_allocated()    / 1024**2
        resrv = torch.cuda.memory_reserved()     / 1024**2
        peak  = torch.cuda.max_memory_allocated() / 1024**2
        return (
            f"VRAM : allouée={alloc:.0f}MB "
            f"réservée={resrv:.0f}MB "
            f"pic={peak:.0f}MB / ~6000MB"
        )


# ===========================================================================
# SECTION 9 — POINT D'ENTRÉE
# ===========================================================================

def create_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entraînement DDPM pour segmentation BraTS2020",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--profile", choices=["rtx4050", "debug", "paper"],
                        default="rtx4050")
    parser.add_argument("--epochs",       type=int,   default=300)
    parser.add_argument("--resume",       type=str,   default=None, metavar="PATH")
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--batch_size",   type=int,   default=None)
    parser.add_argument("--save_interval",type=int,   default=None)
    parser.add_argument("--log_interval", type=int,   default=None)
    parser.add_argument("--num_channels", type=int,   default=None)
    parser.add_argument("--seed",         type=int,   default=None)
    return parser


def apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    import dataclasses
    train_kwargs, model_kwargs, hw_kwargs = {}, {}, {}

    if args.lr            is not None: train_kwargs["lr"]            = args.lr
    if args.save_interval is not None: train_kwargs["save_interval"] = args.save_interval
    if args.log_interval  is not None: train_kwargs["log_interval"]  = args.log_interval
    if args.seed          is not None: train_kwargs["seed"]          = args.seed
    if args.num_channels  is not None: model_kwargs["num_channels"]  = args.num_channels
    if args.batch_size    is not None: hw_kwargs["batch_size"]       = args.batch_size

    if not any([train_kwargs, model_kwargs, hw_kwargs]):
        return cfg

    new_train = dataclasses.replace(cfg.train, **train_kwargs)   if train_kwargs else cfg.train
    new_model = dataclasses.replace(cfg.model, **model_kwargs)   if model_kwargs else cfg.model
    new_hw    = dataclasses.replace(cfg.hardware, **hw_kwargs)   if hw_kwargs    else cfg.hardware
    return dataclasses.replace(cfg, train=new_train, model=new_model, hardware=new_hw)


def main() -> None:
    parser = create_argparser()
    args   = parser.parse_args()

    profile_map = {
        "rtx4050": get_config_rtx4050,
        "debug":   get_config_debug,
        "paper":   get_config_paper,
    }
    cfg = profile_map[args.profile]()
    cfg = apply_overrides(cfg, args)

    print(cfg.summary())
    for w in cfg.validate():
        print(w)
    print()

    trainer = DiffusionTrainer(cfg, resume=args.resume)
    log.info(trainer.vram_summary())

    try:
        trainer.train(num_epochs=args.epochs)
    except KeyboardInterrupt:
        log.info("Interruption — sauvegarde d'urgence...")
        trainer.ckpt_mgr.save(
            step=trainer.global_step, epoch=0,
            model=trainer.model, ema=trainer.ema,
            optimizer=trainer.optimizer, scaler=trainer.scaler,
            best_dice=trainer.best_dice,
        )
        trainer.logger.close()
        log.info("Checkpoint d'urgence sauvegardé.")
        sys.exit(0)


if __name__ == "__main__":
    main()