

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Résolution de la racine du projet
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(os.environ.get("DIFFUSION_PROJECT_ROOT", Path(__file__).parent)).resolve()


# ===========================================================================
# 1. CHEMINS
# ===========================================================================

@dataclass(frozen=True)
class PathConfig:
    root:        Path = _PROJECT_ROOT
    data_dir:    Path = field(default_factory=lambda: _PROJECT_ROOT / "data")
    train_dir:   Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "training")
    test_dir:    Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "testing")
    checkpoints: Path = field(default_factory=lambda: _PROJECT_ROOT / "checkpoints")
    results:     Path = field(default_factory=lambda: _PROJECT_ROOT / "results")
    plots:       Path = field(default_factory=lambda: _PROJECT_ROOT / "plots")
    logs:        Path = field(default_factory=lambda: _PROJECT_ROOT / "logs")
    tb_logs:     Path = field(default_factory=lambda: _PROJECT_ROOT / "logs" / "tensorboard")

    def make_dirs(self) -> None:
        for attr in ("data_dir", "train_dir", "test_dir",
                     "checkpoints", "results", "plots", "logs", "tb_logs"):
            getattr(self, attr).mkdir(parents=True, exist_ok=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root).resolve())
        for attr in ("data_dir", "train_dir", "test_dir",
                     "checkpoints", "results", "plots", "logs", "tb_logs"):
            p = getattr(self, attr)
            if not Path(p).is_absolute():
                object.__setattr__(self, attr, (self.root / p).resolve())
            else:
                object.__setattr__(self, attr, Path(p).resolve())


# ===========================================================================
# 2. HYPERPARAMÈTRES DIFFUSION
# ===========================================================================

@dataclass(frozen=True)
class DiffusionConfig:
    timesteps:              int                         = 1000
    ddim_steps:             Optional[int]               = 100
    noise_schedule:         Literal["linear", "cosine"] = "cosine"  # FIX: cosine par défaut
    predict_xstart:         bool                        = False
    learn_sigma:            bool                        = False      # FIX: False → out_channels=1
    rescale_timesteps:      bool                        = False
    rescale_learned_sigmas: bool                        = False
    use_kl:                 bool                        = False
    num_ensemble:           int                         = 3          # FIX: 5→3 pour 6GB VRAM

    @property
    def use_ddim(self) -> bool:
        return self.ddim_steps is not None

    @property
    def effective_steps(self) -> int:
        return self.ddim_steps if self.use_ddim else self.timesteps


# ===========================================================================
# 3. ARCHITECTURE DU MODÈLE
# ===========================================================================

@dataclass(frozen=True)
class ModelConfig:
    image_size:              int   = 224
    in_channels:             int   = 5    # [t1, t1ce, t2, flair, seg_noisy]
    # out_channels est déduit dynamiquement — NE PAS TOUCHER
    num_channels:            int   = 64
    num_res_blocks:          int   = 2
    attention_resolutions:   str   = "16"
    num_heads:               int   = 1
    dropout:                 float = 0.1  # FIX: 0.0→0.1 régularisation contre overfitting
    channel_mult:            str   = ""
    use_scale_shift_norm:    bool  = True  # FIX: activer FiLM (meilleure stabilité)
    resblock_updown:         bool  = False
    use_new_attention_order: bool  = False
    use_checkpoint:          bool  = True
    class_cond:              bool  = False


# ===========================================================================
# 4. HARDWARE & PRÉCISION
# ===========================================================================

def _default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


@dataclass(frozen=True)
class HardwareConfig:
    device:          str  = field(default_factory=_default_device)
    mixed_precision: bool = False
    batch_size:      int  = 1
    microbatch:      int  = -1
    num_workers:     int  = 2
    pin_memory:      bool = True
    prefetch_factor: int  = 2

    def __post_init__(self) -> None:
        if self.device != "cuda":
            object.__setattr__(self, "pin_memory", False)


# ===========================================================================
# 5. NORMALISATION DES MODALITÉS IRM
# ===========================================================================

@dataclass(frozen=True)
class NormalizationConfig:
    """
    AJOUT : use_augmentation — flip horizontal/vertical aléatoire appliqué
    simultanément à l'image IRM et au masque de segmentation.
    Critique pour briser l'overfitting sur BraTS (symétrie cérébrale).
    """
    zscore_per_volume:     bool  = True
    zscore_nonzero_only:   bool  = True
    clip_zscore:           bool  = True
    clip_value:            float = 3.0
    minmax_fallback:       bool  = False
    filter_empty_slices:   bool  = True
    empty_slice_threshold: float = 0.001
    use_augmentation:      bool  = True   # NOUVEAU


# ===========================================================================
# 6. ENTRAÎNEMENT
# ===========================================================================

@dataclass(frozen=True)
class TrainConfig:
    seed:               int   = 42
    lr:                 float = 1e-4
    weight_decay:       float = 1e-4   # FIX: 0.0→1e-4 régularisation L2 légère
    ema_rate:           str   = "0.9999"
    lr_anneal_steps:    int   = 0
    log_interval:       int   = 100
    save_interval:      int   = 5000
    resume_checkpoint:  str   = ""
    validate_interval:  int   = 0
    schedule_sampler:   Literal["uniform", "loss-second-moment"] = "uniform"
    fp16_scale_growth:  float = 1e-3


# ===========================================================================
# 7. LOGGING
# ===========================================================================

@dataclass(frozen=True)
class LoggingConfig:
    use_tensorboard:    bool = True
    log_images:         bool = True
    log_histograms:     bool = False
    image_log_interval: int  = 500
    flush_secs:         int  = 30
    use_stdout:         bool = True
    use_csv:            bool = True


# ===========================================================================
# 8. CONFIGURATION GLOBALE
# ===========================================================================

@dataclass(frozen=True)
class Config:
    paths:         PathConfig          = field(default_factory=PathConfig)
    diffusion:     DiffusionConfig     = field(default_factory=DiffusionConfig)
    model:         ModelConfig         = field(default_factory=ModelConfig)
    hardware:      HardwareConfig      = field(default_factory=HardwareConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    train:         TrainConfig         = field(default_factory=TrainConfig)
    logging:       LoggingConfig       = field(default_factory=LoggingConfig)

    def summary(self) -> str:
        out_ch = 2 if self.diffusion.learn_sigma else 1
        lines = [
            "=" * 60,
            "  DIFFUSION SEGMENTATION — CONFIGURATION ACTIVE",
            "=" * 60,
            f"  Racine projet   : {self.paths.root}",
            f"  Device          : {self.hardware.device}",
            f"  Mixed precision : {self.hardware.mixed_precision}",
            f"  Batch size      : {self.hardware.batch_size}",
            "",
            f"  Timesteps       : {self.diffusion.timesteps}",
            f"  DDIM actif      : {self.diffusion.use_ddim} "
            f"({'→ ' + str(self.diffusion.ddim_steps) + ' steps' if self.diffusion.use_ddim else ''})",
            f"  Noise schedule  : {self.diffusion.noise_schedule}",
            f"  Learn sigma     : {self.diffusion.learn_sigma}",
            f"  Num ensemble    : {self.diffusion.num_ensemble}",
            "",
            f"  Image size      : {self.model.image_size}×{self.model.image_size}",
            f"  Canaux entrée   : {self.model.in_channels}",
            f"  Canaux sortie   : {out_ch} (déduit de learn_sigma)",
            f"  num_channels    : {self.model.num_channels}",
            f"  use_scale_shift : {self.model.use_scale_shift_norm}",
            f"  Dropout         : {self.model.dropout}",
            "",
            f"  Z-score norm    : {self.normalization.zscore_per_volume} "
            f"(non-zero only: {self.normalization.zscore_nonzero_only})",
            f"  Augmentation    : {self.normalization.use_augmentation}",
            "",
            f"  Learning rate   : {self.train.lr}",
            f"  Weight decay    : {self.train.weight_decay}",
            f"  Seed            : {self.train.seed}",
            f"  TensorBoard     : {self.logging.use_tensorboard} "
            f"→ {self.paths.tb_logs}",
            "=" * 60,
        ]
        return "\n".join(lines)

    def validate(self) -> list[str]:
        warnings: list[str] = []

        if self.diffusion.use_ddim and self.diffusion.ddim_steps >= self.diffusion.timesteps:
            warnings.append(
                f"[WARN] ddim_steps ({self.diffusion.ddim_steps}) >= timesteps "
                f"({self.diffusion.timesteps}) : DDIM n'apporte aucune accélération."
            )

        if self.model.num_channels > 64 and self.hardware.batch_size > 1:
            warnings.append(
                f"[WARN] num_channels={self.model.num_channels} avec "
                f"batch_size={self.hardware.batch_size} risque un OOM sur RTX 4050 6GB."
            )

        if self.train.seed == -1:
            warnings.append("[WARN] seed=-1 : entraînement non reproductible.")

        if not self.normalization.zscore_per_volume:
            warnings.append(
                "[WARN] zscore_per_volume=False : instabilité d'entraînement probable."
            )

        if not self.normalization.use_augmentation:
            warnings.append(
                "[WARN] use_augmentation=False : risque fort d'overfitting sur BraTS."
            )

        return warnings


# ===========================================================================
# 9. INSTANCE GLOBALE
# ===========================================================================

cfg = Config()


# ===========================================================================
# 10. PROFILS PRÉDÉFINIS
# ===========================================================================

def get_config_debug() -> Config:
    return Config(
        diffusion=DiffusionConfig(timesteps=100, ddim_steps=10, num_ensemble=2,
                                   noise_schedule="cosine", learn_sigma=False),
        model=ModelConfig(image_size=128, num_channels=32, num_res_blocks=1,
                          use_scale_shift_norm=True, dropout=0.1),
        hardware=HardwareConfig(batch_size=1, num_workers=0),
        train=TrainConfig(log_interval=10, save_interval=50, seed=0, weight_decay=1e-4),
        normalization=NormalizationConfig(use_augmentation=True),
        logging=LoggingConfig(image_log_interval=10),
    )


def get_config_rtx4050() -> Config:

    return Config(
        diffusion=DiffusionConfig(
            timesteps=1000,
            ddim_steps=100,
            noise_schedule="cosine",    # FIX
            learn_sigma=False,          # FIX
            num_ensemble=3,             # FIX : 5→3
        ),
        model=ModelConfig(
            image_size=224,
            num_channels=64,
            num_res_blocks=2,
            attention_resolutions="16",
            num_heads=1,
            use_checkpoint=True,
            use_scale_shift_norm=True,  # FIX
            dropout=0.1,                # FIX
        ),
        hardware=HardwareConfig(
            device="cuda",
            mixed_precision=False,  # FIX AMP : desactive - incompatible avec
            # gradient_checkpoint + GroupNorm32 sur PyTorch 2.x.
            # use_checkpoint=True economise deja ~30% VRAM (suffisant pour 6GB).
            # Estimation VRAM fp32 + checkpoint : ~1.8GB / 6GB.
            batch_size=2,
            num_workers=0,
            pin_memory=True,
        ),
        normalization=NormalizationConfig(
            zscore_per_volume=True,
            zscore_nonzero_only=True,
            clip_zscore=True,
            clip_value=3.0,
            filter_empty_slices=True,
            use_augmentation=True,      # FIX
        ),
        train=TrainConfig(
            seed=42,
            lr=1e-4,
            weight_decay=1e-4,          # FIX
            ema_rate="0.9999",
            log_interval=100,
            save_interval=5000,
        ),
        logging=LoggingConfig(
            use_tensorboard=True,
            log_images=True,
            image_log_interval=500,
        ),
    )


def get_config_paper() -> Config:
    return Config(
        diffusion=DiffusionConfig(
            timesteps=1000,
            noise_schedule="cosine",
            learn_sigma=True,
            num_ensemble=5,
        ),
        model=ModelConfig(
            image_size=256,
            num_channels=128,
            num_res_blocks=2,
            attention_resolutions="",# "16" j ai désactivé pour l'ancien checkpoint
            num_heads=1,
            use_scale_shift_norm=True,
            dropout=0.0,
        ),
        hardware=HardwareConfig(
            batch_size=10,
            mixed_precision=False,
        ),
        train=TrainConfig(lr=1e-4, seed=42, weight_decay=0.0),
        normalization=NormalizationConfig(use_augmentation=True),
    )


# ===========================================================================
# 11. POINT D'ENTRÉE
# ===========================================================================

if __name__ == "__main__":
    import sys

    profile = sys.argv[1] if len(sys.argv) > 1 else "rtx4050"
    profile_map = {
        "debug":   get_config_debug,
        "rtx4050": get_config_rtx4050,
        "paper":   get_config_paper,
    }

    if profile not in profile_map:
        print(f"Profils disponibles : {list(profile_map.keys())}")
        sys.exit(1)

    active_cfg = profile_map[profile]()
    print(active_cfg.summary())

    warnings = active_cfg.validate()
    if warnings:
        print("\n--- WARNINGS ---")
        for w in warnings:
            print(w)
    else:
        print("\n✓ Configuration valide, aucun warning.")
