from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast

from config import Config, get_config_rtx4050, get_config_debug, get_config_paper
from dataset import BraTSDataset, build_dataloader, MODALITY_ORDER
from unet import build_unet_from_config
from train import EMAModel, LinearNoiseScheduler, CosineNoiseScheduler, build_scheduler, set_global_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sample")


# ===========================================================================
# SECTION 1 — MÉTRIQUES MÉDICALES
# ===========================================================================

def dice_score(pred: np.ndarray, target: np.ndarray, num_classes: int = 1) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if num_classes == 1:
        pred_bin   = (pred > 0).astype(np.float32)
        target_bin = (target > 0).astype(np.float32)
        intersection = (pred_bin * target_bin).sum()
        union        = pred_bin.sum() + target_bin.sum()
        metrics["dice_binary"] = float(2.0 * intersection / union) if union > 0 else 1.0
    else:
        for c in range(1, num_classes + 1):
            pred_c   = (pred == c).astype(np.float32)
            target_c = (target == c).astype(np.float32)
            inter    = (pred_c * target_c).sum()
            u        = pred_c.sum() + target_c.sum()
            metrics[f"dice_class_{c}"] = float(2.0 * inter / u) if u > 0 else 1.0
        metrics["dice_mean"] = float(np.mean([
            v for k, v in metrics.items() if k.startswith("dice_class_")
        ]))
    return metrics


def iou_score(pred: np.ndarray, target: np.ndarray, num_classes: int = 1) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if num_classes == 1:
        pred_bin   = (pred > 0).astype(np.float32)
        target_bin = (target > 0).astype(np.float32)
        inter      = (pred_bin * target_bin).sum()
        union      = ((pred_bin + target_bin) > 0).astype(np.float32).sum()
        metrics["iou_binary"] = float(inter / union) if union > 0 else 1.0
    else:
        for c in range(1, num_classes + 1):
            pred_c   = (pred == c).astype(np.float32)
            target_c = (target == c).astype(np.float32)
            inter    = (pred_c * target_c).sum()
            union    = ((pred_c + target_c) > 0).astype(np.float32).sum()
            metrics[f"iou_class_{c}"] = float(inter / union) if union > 0 else 1.0
        metrics["iou_mean"] = float(np.mean([
            v for k, v in metrics.items() if k.startswith("iou_class_")
        ]))
    return metrics


def hausdorff_distance(pred: np.ndarray, target: np.ndarray, num_classes: int = 1) -> dict[str, float]:
    from scipy.ndimage import binary_erosion
    from scipy.spatial.distance import directed_hausdorff

    metrics: dict[str, float] = {}

    def _get_contour(mask: np.ndarray) -> np.ndarray:
        if mask.sum() == 0:
            return mask
        return mask & ~binary_erosion(mask, iterations=1)

    def _hd95(pm: np.ndarray, tm: np.ndarray) -> float:
        if pm.sum() == 0 and tm.sum() == 0:
            return 0.0
        if pm.sum() == 0 or tm.sum() == 0:
            return float(max(pm.shape))
        pc = np.argwhere(_get_contour(pm))
        tc = np.argwhere(_get_contour(tm))
        if len(pc) == 0 or len(tc) == 0:
            return float(max(pm.shape))
        d1 = directed_hausdorff(pc, tc)[0]
        d2 = directed_hausdorff(tc, pc)[0]
        return float(max(d1, d2))

    if num_classes == 1:
        metrics["hd95_binary"] = _hd95(pred > 0, target > 0)
    else:
        for c in range(1, num_classes + 1):
            metrics[f"hd95_class_{c}"] = _hd95(pred == c, target == c)
        metrics["hd95_mean"] = float(np.mean([
            v for k, v in metrics.items() if k.startswith("hd95_class_")
        ]))
    return metrics


# ===========================================================================
# SECTION 2 — SAMPLERS (DDPM / DDIM)
# ===========================================================================

class BaseSampler:
    def __init__(
        self,
        scheduler: LinearNoiseScheduler,
        model: torch.nn.Module,
        cfg: Config,
    ):
        self.scheduler  = scheduler
        self.model      = model
        self.cfg        = cfg
        self.device     = cfg.hardware.device
        self._use_amp   = (self.device == "cuda" and cfg.hardware.mixed_precision)
        self.learn_sigma = cfg.diffusion.learn_sigma

    @torch.no_grad()
    def sample(self, image: torch.Tensor, num_samples: int = 1) -> list[torch.Tensor]:
        raise NotImplementedError

    def _predict_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        image: torch.Tensor,
    ) -> torch.Tensor:
       
        x_input = torch.cat([image, x_t], dim=1)   # (N, 5, H, W)

        if self._use_amp:
            with autocast(device_type="cuda", enabled=True):
                model_out = self.model(x_input.float(), t)
        else:
            model_out = self.model(x_input.float(), t)

        if self.learn_sigma:
            # Split : [pred_noise | log_variance] → on prend pred_noise
            pred_noise, _ = torch.split(model_out, model_out.shape[1] // 2, dim=1)
        else:
            pred_noise = model_out   # out_channels=1, pas de split nécessaire

        return pred_noise


class DDPMSampler(BaseSampler):
    @torch.no_grad()
    def sample(self, image: torch.Tensor, num_samples: int = 1) -> list[torch.Tensor]:
        N, _, H, W = image.shape
        T          = self.scheduler.T
        samples    = []

        for s_idx in range(num_samples):
            log.info("DDPM sample %d/%d", s_idx + 1, num_samples)
            x_t = torch.randn(N, 1, H, W, device=self.device)

            for t_idx in range(T - 1, -1, -1):
                t          = torch.full((N,), t_idx, device=self.device, dtype=torch.long)
                pred_noise = self._predict_noise(x_t, t, image)

                alpha_t      = self.scheduler.alphas[t_idx]
                alpha_bar_t  = self.scheduler.alphas_cumprod[t_idx]
                alpha_bar_p  = self.scheduler.alphas_cumprod_prev[t_idx]
                beta_t       = self.scheduler.betas[t_idx]

                pred_x0 = (x_t - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

                coef1 = torch.sqrt(alpha_bar_p) * beta_t / (1 - alpha_bar_t)
                coef2 = torch.sqrt(alpha_t) * (1 - alpha_bar_p) / (1 - alpha_bar_t)
                mean  = coef1 * pred_x0 + coef2 * x_t

                if t_idx > 0:
                    variance = self.scheduler.posterior_variance[t_idx]
                    x_t      = mean + torch.sqrt(variance) * torch.randn_like(x_t)
                else:
                    x_t = mean

            samples.append(x_t)
            # Libération VRAM entre les membres de l'ensemble
            if self.device == "cuda":
                torch.cuda.empty_cache()

        return samples


class DDIMSampler(BaseSampler):
    def __init__(
        self,
        scheduler: LinearNoiseScheduler,
        model: torch.nn.Module,
        cfg: Config,
        eta: float = 0.0,
    ):
        super().__init__(scheduler, model, cfg)
        self.eta = eta

    @torch.no_grad()
    def sample(self, image: torch.Tensor, num_samples: int = 1) -> list[torch.Tensor]:
        N, _, H, W = image.shape
        T          = self.scheduler.T
        ddim_steps = self.cfg.diffusion.ddim_steps or 100
        timesteps  = torch.linspace(T - 1, 0, ddim_steps, dtype=torch.long)
        samples    = []

        for s_idx in range(num_samples):
            log.info("DDIM sample %d/%d (%d steps)", s_idx + 1, num_samples, ddim_steps)
            x_t = torch.randn(N, 1, H, W, device=self.device)

            for i, t_curr in enumerate(timesteps.tolist()):
                t_curr = int(t_curr)
                t      = torch.full((N,), t_curr, device=self.device, dtype=torch.long)

                pred_noise   = self._predict_noise(x_t, t, image)
                alpha_bar_t  = self.scheduler.alphas_cumprod[t_curr]

                pred_x0 = (x_t - torch.sqrt(1 - alpha_bar_t) * pred_noise) / torch.sqrt(alpha_bar_t)
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

                if i < len(timesteps) - 1:
                    t_next       = int(timesteps[i + 1].item())
                    alpha_bar_n  = self.scheduler.alphas_cumprod[t_next]
                    sigma        = self._sigma(t_curr, t_next)
                    dir_xt       = torch.sqrt(
                        (1 - alpha_bar_n - self.eta**2 * sigma**2).clamp(min=0)
                    ) * pred_noise

                    if self.eta > 0:
                        x_t = torch.sqrt(alpha_bar_n) * pred_x0 + dir_xt + self.eta * sigma * torch.randn_like(x_t)
                    else:
                        x_t = torch.sqrt(alpha_bar_n) * pred_x0 + dir_xt
                else:
                    x_t = pred_x0

            samples.append(x_t)
            if self.device == "cuda":
                torch.cuda.empty_cache()

        return samples

    def _sigma(self, t: int, t_prev: int) -> torch.Tensor:
        ab_t    = self.scheduler.alphas_cumprod[t]
        # CORRECTION BUG #G : torch.tensor(1.0) doit être sur le même device
        # que alphas_cumprod pour éviter une erreur de device mismatch en CUDA.
        if t_prev >= 0:
            ab_prev = self.scheduler.alphas_cumprod[t_prev]
        else:
            ab_prev = torch.ones(1, device=ab_t.device, dtype=ab_t.dtype)
        return torch.sqrt(
            ((1 - ab_prev) / (1 - ab_t)).clamp(min=0) * (1 - ab_t / ab_prev.clamp(min=1e-8))
        )


# ===========================================================================
# SECTION 3 — ENSEMBLE ET FUSION
# ===========================================================================

class EnsembleSampler:
    def __init__(self, base_sampler: BaseSampler, num_ensemble: int = 3):
        self.base_sampler = base_sampler
        self.num_ensemble = num_ensemble
        self.device       = base_sampler.device

    @torch.no_grad()
    def sample(
        self,
        image: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        log.info("Ensemble : %d membres...", self.num_ensemble)
        all_samples = self.base_sampler.sample(image, num_samples=self.num_ensemble)

        stacked = torch.stack(all_samples, dim=0)          # (E, N, 1, H, W)
        probs   = torch.sigmoid(stacked)

        final_pred  = probs.mean(dim=0)                    # (N, 1, H, W)
        uncertainty = probs.var(dim=0)                     # (N, 1, H, W)

        log.info("Ensemble terminé. Prédiction shape : %s", tuple(final_pred.shape))
        return final_pred, uncertainty, all_samples


# ===========================================================================
# SECTION 4 — POST-TRAITEMENT (BUG #7 CORRIGÉ)
# ===========================================================================

def compute_dynamic_threshold(pred_np: np.ndarray, percentile: float = 85.0) -> float:
    
    flat = pred_np.flatten()
    if flat.max() - flat.min() < 1e-6:
        return 0.5  # prédiction dégénérée (tout identique)
    return float(np.percentile(flat, percentile))


def morphological_cleanup(mask: np.ndarray, min_size: int = 50) -> np.ndarray:
    """
    Lissage morphologique post-inférence pour supprimer les artefacts.

    Opérations :
      1. Suppression des composantes connexes < min_size pixels (bruit isolé)
      2. Fermeture morphologique (comble les trous dans le masque tumoral)

    Ces deux opérations sont standard en segmentation médicale pour
    améliorer la régularité anatomique du masque produit.
    """
    from scipy.ndimage import binary_closing, label

    out = mask.copy()

    # 1. Suppression des petits îlots isolés
    labeled, n_features = label(out)
    for i in range(1, n_features + 1):
        component = labeled == i
        if component.sum() < min_size:
            out[component] = 0

    # 2. Fermeture morphologique (structure 3×3) pour combler les trous
    if out.sum() > 0:
        structure = np.ones((3, 3), dtype=bool)
        out = binary_closing(out, structure=structure).astype(np.uint8)

    return out


def postprocess_prediction(
    pred: torch.Tensor,
    threshold: float = 0.5,
    use_dynamic_threshold: bool = True,
    dynamic_percentile: float = 85.0,
    cleanup: bool = True,
    min_component_size: int = 50,
    num_classes: int = 1,
) -> np.ndarray:
    """
    Post-traitement complet : seuil (fixe ou dynamique) + nettoyage morphologique.
    
    """
    pred_np = pred.detach().cpu().numpy()   # (N, 1, H, W)

    if num_classes == 1:
        masks = []
        for i in range(pred_np.shape[0]):
            prob_map = pred_np[i, 0]   # (H, W)

            # Seuil dynamique ou fixe
            if use_dynamic_threshold:
                thr = compute_dynamic_threshold(prob_map, percentile=dynamic_percentile)
            else:
                thr = threshold

            binary = (prob_map > thr).astype(np.uint8)

            # Nettoyage morphologique
            if cleanup:
                binary = morphological_cleanup(binary, min_size=min_component_size)

            masks.append(binary)

        return np.stack(masks, axis=0)   # (N, H, W)
    else:
        return np.argmax(pred_np, axis=1).astype(np.uint8)


# ===========================================================================
# SECTION 5 — VISUALISATION
# ===========================================================================

def plot_inference_grid(
    image: np.ndarray,
    ground_truth: Optional[np.ndarray],
    prediction: np.ndarray,
    uncertainty: np.ndarray,
    slice_id: str,
    metrics: Optional[dict] = None,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f"Slice : {slice_id}", fontsize=14, fontweight="bold")

    flair = image[3] if image.shape[0] >= 4 else image[0]

    axes[0].imshow(flair, cmap="gray")
    axes[0].set_title("IRM (FLAIR)")
    axes[0].axis("off")

    if ground_truth is not None:
        axes[1].imshow(flair, cmap="gray", alpha=0.7)
        axes[1].imshow(ground_truth, cmap="Reds", alpha=0.5)
        axes[1].set_title("Ground Truth")
    else:
        axes[1].text(0.5, 0.5, "No GT\n(test mode)",
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(flair, cmap="gray", alpha=0.7)
    axes[2].imshow(prediction, cmap="Blues", alpha=0.5)
    axes[2].set_title("Prédiction")
    axes[2].axis("off")

    im = axes[3].imshow(uncertainty, cmap="hot")
    axes[3].set_title("Incertitude (Variance)")
    axes[3].axis("off")
    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    if metrics:
        txt = "\n".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        fig.text(0.5, 0.02, txt, ha="center", fontsize=10,
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        log.info("Visualisation sauvegardée : %s", save_path)

    return fig


# ===========================================================================
# SECTION 6 — SAUVEGARDE NIfTI
# ===========================================================================

def save_prediction_as_nifti(
    prediction: np.ndarray,
    reference_path: Path,
    output_path: Path,
) -> None:
    try:
        ref_img = nib.load(str(reference_path))
        affine  = ref_img.affine
        header  = ref_img.header
    except Exception:
        log.warning("Référence NIfTI introuvable : %s — affine identité.", reference_path)
        affine  = np.eye(4)
        header  = None

    if prediction.ndim == 2:
        prediction = prediction[:, :, np.newaxis]

    nib.save(
        nib.Nifti1Image(prediction.astype(np.float32), affine, header),
        str(output_path),
    )
    log.info("NIfTI sauvegardé : %s", output_path)


# ===========================================================================
# SECTION 7 — CHARGEMENT MODÈLE
# ===========================================================================

def load_model_from_checkpoint(
    checkpoint_path: str,
    cfg: Config,
    device: str,
) -> tuple[torch.nn.Module, EMAModel]:
    log.info("Chargement checkpoint : %s", checkpoint_path)

    model = build_unet_from_config(cfg).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    log.info("Profil checkpoint : %s", ckpt.get("config_profile", "inconnu"))

    ema_rate = float(cfg.train.ema_rate.split(",")[0])
    ema      = EMAModel(model, decay=ema_rate)

    if "ema_state" in ckpt and ckpt["ema_state"] is not None:
        ema.load_state_dict(ckpt["ema_state"])
        log.info("EMA state chargé (decay=%.4f)", ema_rate)
    else:
        log.warning("EMA state absent — utilisation des poids bruts")

    if "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)

    ema.apply_shadow(model)
    log.info("Poids EMA appliqués.")

    model.eval()
    return model, ema


# ===========================================================================
# SECTION 8 — PIPELINE D'INFÉRENCE
# ===========================================================================

class InferencePipeline:

    def __init__(
        self,
        cfg: Config,
        checkpoint_path: str,
        output_dir: Path,
        sampler_type: str = "ddim",
        num_ensemble: int = 3,
        threshold: float = 0.5,
        use_dynamic_threshold: bool = True,
        dynamic_percentile: float = 85.0,
        cleanup: bool = True,
        min_component_size: int = 50,
        num_classes: int = 1,
        eta: float = 0.0,
    ):
        self.cfg                   = cfg
        self.device                = cfg.hardware.device
        self.output_dir            = Path(output_dir)
        self.sampler_type          = sampler_type
        self.num_ensemble          = num_ensemble
        self.threshold             = threshold
        self.use_dynamic_threshold = use_dynamic_threshold
        self.dynamic_percentile    = dynamic_percentile
        self.cleanup               = cleanup
        self.min_component_size    = min_component_size
        self.num_classes           = num_classes

        self.nifti_dir = self.output_dir / "nifti"
        self.viz_dir   = self.output_dir / "visualizations"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.nifti_dir.mkdir(exist_ok=True)
        self.viz_dir.mkdir(exist_ok=True)

        self.model, self.ema = load_model_from_checkpoint(checkpoint_path, cfg, self.device)

        # BUG #6 CORRIGÉ : scheduler instancié via factory (cosine ou linéaire)
        self.scheduler = build_scheduler(cfg)

        if sampler_type == "ddpm":
            base_sampler = DDPMSampler(self.scheduler, self.model, cfg)
        elif sampler_type == "ddim":
            base_sampler = DDIMSampler(self.scheduler, self.model, cfg, eta=eta)
        else:
            raise ValueError(f"Sampler inconnu : {sampler_type}")

        self.sampler = EnsembleSampler(base_sampler, num_ensemble=num_ensemble)

        log.info(
            "Pipeline : %s | ensemble=%d | seuil=%s (p=%.0f) | cleanup=%s | device=%s",
            sampler_type, num_ensemble,
            "dynamique" if use_dynamic_threshold else f"fixe={threshold}",
            dynamic_percentile, cleanup, self.device,
        )

    @torch.no_grad()
    def run_on_dataloader(self, dataloader, mode: str = "val") -> list[dict]:
        results = []
        log.info("Inférence sur %d batches...", len(dataloader))

        for batch_idx, batch in enumerate(dataloader):
            log.info("Batch %d/%d", batch_idx + 1, len(dataloader))

            if mode == "test":
                image, slice_ids = batch
                ground_truth     = None
            else:
                image, ground_truth = batch
                slice_ids = [f"slice_{batch_idx}_{i}" for i in range(image.shape[0])]

            image = image.to(self.device, non_blocking=True)
            if ground_truth is not None:
                ground_truth = ground_truth.to(self.device, non_blocking=True)

            final_pred, uncertainty, _ = self.sampler.sample(image)

            # BUG #7 CORRIGÉ : seuil dynamique + cleanup morphologique
            pred_mask    = postprocess_prediction(
                final_pred,
                threshold=self.threshold,
                use_dynamic_threshold=self.use_dynamic_threshold,
                dynamic_percentile=self.dynamic_percentile,
                cleanup=self.cleanup,
                min_component_size=self.min_component_size,
                num_classes=self.num_classes,
            )
            uncertainty_np = uncertainty.detach().cpu().numpy()[:, 0]

            for i in range(image.shape[0]):
                slice_id = slice_ids[i] if isinstance(slice_ids, list) else str(slice_ids[i])

                metrics = None
                if ground_truth is not None:
                    gt_np   = ground_truth[i, 0].detach().cpu().numpy()
                    pred_np = pred_mask[i]
                    metrics = {}
                    metrics.update(dice_score(pred_np, gt_np, self.num_classes))
                    metrics.update(iou_score(pred_np, gt_np, self.num_classes))
                    metrics.update(hausdorff_distance(pred_np, gt_np, self.num_classes))

                nifti_path = self.nifti_dir / f"{slice_id}_pred.nii.gz"
                ref_path   = self._find_reference_nifti(slice_id)
                save_prediction_as_nifti(pred_mask[i], ref_path, nifti_path)

                unc_path = self.nifti_dir / f"{slice_id}_uncertainty.nii.gz"
                save_prediction_as_nifti(uncertainty_np[i], ref_path, unc_path)

                viz_path = self.viz_dir / f"{slice_id}.png"
                fig = plot_inference_grid(
                    image=image[i].detach().cpu().numpy(),
                    ground_truth=(
                        ground_truth[i, 0].detach().cpu().numpy()
                        if ground_truth is not None else None
                    ),
                    prediction=pred_mask[i],
                    uncertainty=uncertainty_np[i],
                    slice_id=slice_id,
                    metrics=metrics,
                    save_path=viz_path,
                )
                plt.close(fig)

                results.append({
                    "slice_id":  slice_id,
                    "metrics":   metrics,
                    "nifti_path": str(nifti_path),
                    "viz_path":   str(viz_path),
                })

                if metrics:
                    log.info(
                        "Slice %s | Dice=%.4f | IoU=%.4f | HD95=%.2f",
                        slice_id,
                        metrics.get("dice_binary",  metrics.get("dice_mean", 0)),
                        metrics.get("iou_binary",   metrics.get("iou_mean", 0)),
                        metrics.get("hd95_binary",  metrics.get("hd95_mean", 0)),
                    )

        return results

    def _find_reference_nifti(self, slice_id: str) -> Path:
        for base_dir in [self.cfg.paths.train_dir, self.cfg.paths.test_dir]:
            candidate = base_dir / slice_id
            if candidate.exists():
                nii_files = list(candidate.glob("*.nii.gz"))
                if nii_files:
                    return nii_files[0]

        for root, _, files in os.walk(self.cfg.paths.data_dir):
            for f in files:
                if f.endswith(".nii.gz"):
                    return Path(root) / f

        log.warning("Aucun NIfTI de référence pour %s — affine identité.", slice_id)
        return self.cfg.paths.data_dir / "dummy.nii.gz"

    def save_summary(self, results: list[dict]) -> None:
        import csv

        summary_path = self.output_dir / "summary.csv"
        valid = [r for r in results if r.get("metrics")]

        if not valid:
            log.warning("Aucune métrique à sauvegarder (mode test ?).")
            return

        fieldnames = ["slice_id"] + list(valid[0]["metrics"].keys())
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in valid:
                writer.writerow({"slice_id": r["slice_id"], **r["metrics"]})

            means = {
                k: float(np.mean([r["metrics"][k] for r in valid]))
                for k in valid[0]["metrics"]
            }
            writer.writerow({"slice_id": "MEAN", **means})
            log.info("Moyennes validation : %s", {k: f"{v:.4f}" for k, v in means.items()})

        log.info("Résumé sauvegardé : %s", summary_path)


# ===========================================================================
# SECTION 9 — SPLIT VAL / DATALOADER
# ===========================================================================

def build_val_dataloader(cfg: Config, val_ratio: float = 0.2):
    full_dataset = BraTSDataset(
        data_dir=cfg.paths.train_dir,
        mode="train",
        image_size=cfg.model.image_size,
        norm_cfg=cfg.normalization,
        verbose=False,
    )

    n_total = len(full_dataset)
    n_val   = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(cfg.train.seed)
    train_sub, val_sub = torch.utils.data.random_split(
        full_dataset, [n_train, n_val], generator=generator
    )
    log.info("Split train/val : %d / %d (ratio %.2f)", n_train, n_val, val_ratio)

    return torch.utils.data.DataLoader(
        val_sub,
        batch_size=cfg.hardware.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )


# ===========================================================================
# SECTION 10 — POINT D'ENTRÉE CLI
# ===========================================================================

def create_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inférence DDPM/DDIM pour segmentation médicale",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint",  type=str, required=True,
                        help="Chemin vers le checkpoint .pt")
    parser.add_argument("--output_dir",  type=str, default="./results/inference")
    parser.add_argument("--mode",        choices=["val", "test"], default="val")
    parser.add_argument("--sampler",     choices=["ddpm", "ddim"], default="ddim")
    parser.add_argument("--num_ensemble", type=int, default=3)
    parser.add_argument("--eta",         type=float, default=0.0)

    # BUG #7 : nouveaux paramètres de seuil
    parser.add_argument("--threshold",          type=float, default=0.5,
                        help="Seuil fixe (utilisé si --no_dynamic_threshold)")
    parser.add_argument("--no_dynamic_threshold", action="store_true",
                        help="Désactive le seuil dynamique (utilise --threshold)")
    parser.add_argument("--dynamic_percentile", type=float, default=85.0,
                        help="Percentile pour le seuil dynamique (défaut: 85, calibrer sur val)")
    parser.add_argument("--no_cleanup",         action="store_true",
                        help="Désactive le nettoyage morphologique")
    parser.add_argument("--min_component_size", type=int, default=50,
                        help="Taille minimale (px) d'une composante connexe conservée")

    parser.add_argument("--num_classes", type=int, default=1)
    parser.add_argument("--profile",     choices=["rtx4050", "debug", "paper"],
                        default="rtx4050")
    parser.add_argument("--val_ratio",   type=float, default=0.2)
    return parser


def main():
    parser = create_argparser()
    args   = parser.parse_args()

    profile_map = {
        "rtx4050": get_config_rtx4050,
        "debug":   get_config_debug,
        "paper":   get_config_paper,
    }
    cfg = profile_map[args.profile]()
    cfg.paths.make_dirs()
    set_global_seed(cfg.train.seed)

    if args.mode == "val":
        dataloader = build_val_dataloader(cfg, val_ratio=args.val_ratio)
    else:
        dataloader = build_dataloader(cfg, mode="test", shuffle=False)

    pipeline = InferencePipeline(
        cfg=cfg,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        sampler_type=args.sampler,
        num_ensemble=args.num_ensemble,
        threshold=args.threshold,
        use_dynamic_threshold=not args.no_dynamic_threshold,
        dynamic_percentile=args.dynamic_percentile,
        cleanup=not args.no_cleanup,
        min_component_size=args.min_component_size,
        num_classes=args.num_classes,
        eta=args.eta,
    )

    t_start = time.time()
    results = pipeline.run_on_dataloader(dataloader, mode=args.mode)
    pipeline.save_summary(results)

    t_total = time.time() - t_start
    log.info(
        "Inférence terminée : %d slices en %.1fs (%.2f s/slice)",
        len(results), t_total,
        t_total / len(results) if results else 0,
    )


if __name__ == "__main__":
    main()