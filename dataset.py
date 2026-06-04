from __future__ import annotations

import logging
import random
import os
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

MODALITY_SUFFIXES: dict[str, list[str]] = {
    "t1":    ["_t1"],
    "t1ce":  ["_t1ce", "_tce"],
    "t2":    ["_t2"],
    "flair": ["_flair"],
    "seg":   ["_seg"],
}
MODALITY_ORDER: list[str] = ["t1", "t1ce", "t2", "flair"]


def _modality_matches(basename: str, suffixes: list[str]) -> bool:
    b = basename.lower()
    for suf in suffixes:
        s = suf.lower()
        if b.endswith(s):       # Passe 1 : suffixe strict en fin de nom
            return True
        if (s + "_") in b:      # Passe 2 : suffixe suivi d'un underscore
            return True
    return False


# ===========================================================================
# UTILITAIRES
# ===========================================================================

def zscore_normalize_volume(
    vol: np.ndarray,
    nonzero_only: bool = True,
    clip: bool = True,
    clip_value: float = 3.0,
) -> np.ndarray:
    vol = vol.astype(np.float32)
    mask = (vol > 0) if nonzero_only else np.ones_like(vol, dtype=bool)
    if mask.sum() == 0:
        return vol
    mean, std = vol[mask].mean(), vol[mask].std()
    if std < 1e-8:
        return np.zeros_like(vol, dtype=np.float32)
    norm = (vol - mean) / std
    if clip:
        norm = np.clip(norm, -clip_value, clip_value)
    return norm.astype(np.float32)


def center_crop_2d(tensor: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    *_, h, w = tensor.shape

    if h > target_h:
        start_h = (h - target_h) // 2
        tensor = tensor[..., start_h: start_h + target_h, :]
        h = target_h

    if w > target_w:
        start_w = (w - target_w) // 2
        tensor = tensor[..., start_w: start_w + target_w]
        w = target_w

    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)

    if pad_h > 0 or pad_w > 0:
        pad_left   = pad_w // 2
        pad_right  = pad_w - pad_left
        pad_top    = pad_h // 2
        pad_bottom = pad_h - pad_top
        tensor = F.pad(tensor, (pad_left, pad_right, pad_top, pad_bottom), value=0.0)

    return tensor


def detect_modalities(file_list: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    # Trier les modalités : t1ce avant t1 pour éviter les faux positifs
    ordered_mods = ["t1ce", "flair", "t2", "t1", "seg"]
    for mod in ordered_mods:
        suffixes = MODALITY_SUFFIXES[mod]
        for f in file_list:
            base = f.lower().replace(".nii.gz", "").replace(".nii", "")
            if _modality_matches(base, suffixes):
                found[mod] = f
                break
    if len(found) != 5:
        missing = set(MODALITY_SUFFIXES) - set(found)
        raise ValueError(f"Modalités manquantes : {missing}. Fichiers : {file_list}")
    return found


def _worker_init_fn(worker_id: int, seed: int) -> None:
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)


# ===========================================================================
# AUGMENTATION (BUG #4)
# ===========================================================================

def apply_augmentation(
    image: torch.Tensor,
    label: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
 
    # Flip horizontal (axe W)
    if random.random() < 0.5:
        image = torch.flip(image, dims=[-1])
        label = torch.flip(label, dims=[-1])

    # Flip vertical (axe H)
    if random.random() < 0.5:
        image = torch.flip(image, dims=[-2])
        label = torch.flip(label, dims=[-2])

    return image, label


# ===========================================================================
# DATASET
# ===========================================================================

class BraTSDataset(Dataset):

    def __init__(
        self,
        data_dir: str | Path,
        mode: str = "train",
        image_size: int = 224,
        norm_cfg=None,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        self.data_dir  = Path(data_dir).expanduser().resolve()
        self.mode      = mode
        self.image_size = image_size
        self.norm_cfg  = norm_cfg
        self.verbose   = verbose
        self.is_test   = (mode == "test")
        self.is_train  = (mode == "train")

        # Cache dans un sous-dossier frère du data_dir
        self.cache_dir = self.data_dir.parent / "cache_slices"

        # BUG #4 : augmentation uniquement en mode train
        self.use_augmentation = (
            self.is_train
            and norm_cfg is not None
            and getattr(norm_cfg, "use_augmentation", False)
        )

        self._index: list[tuple[Path, int, dict[str, str]]] = []
        self._build_index()

    # -----------------------------------------------------------------------
    # Construction de l'index
    # -----------------------------------------------------------------------

    def _build_index(self) -> None:
        
        patient_dirs = sorted(
            d for d in self.data_dir.iterdir() if d.is_dir()
        )

        skipped_empty = 0
        skipped_missing = 0

        for p_dir in patient_dirs:
            nii_files = [
                f.name for f in p_dir.iterdir()
                if f.name.endswith(".nii.gz") or f.name.endswith(".nii")
            ]

            if len(nii_files) < 5:
                skipped_missing += 1
                continue

            try:
                mod_files = detect_modalities(nii_files)
            except ValueError as e:
                logger.debug("Patient %s ignoré : %s", p_dir.name, e)
                skipped_missing += 1
                continue

            seg_path = p_dir / mod_files["seg"]
            try:
                seg_vol = nib.load(str(seg_path)).get_fdata()
                if seg_vol.ndim not in (3, 4):
                    continue
            except Exception as e:
                logger.warning("Impossible de charger seg %s : %s", seg_path, e)
                continue

            # Nombre de slices axiales
            n_slices = seg_vol.shape[2]

            for z in range(n_slices):
                # Slice de segmentation pour le filtre des slices vides
                seg_slice = seg_vol[:, :, z]
                if seg_slice.ndim > 2:
                    seg_slice = seg_slice[..., 0]  # sécurité si 4D

                tumor_fraction = (seg_slice > 0).mean()

                if (
                    not self.is_test
                    and self.norm_cfg is not None
                    and getattr(self.norm_cfg, "filter_empty_slices", False)
                ):
                    threshold = getattr(self.norm_cfg, "empty_slice_threshold", 0.0)
                    if tumor_fraction < threshold:
                        skipped_empty += 1
                        continue

                # On stocke mod_files dans l'index → plus de scan disque par item
                self._index.append((p_dir, z, mod_files))

        kept = len(self._index)
        logger.info(
            "Index construit : %d slices 2D / %d patients "
            "(%d vides ignorées, %d patients sans modalités)",
            kept, len(patient_dirs), skipped_empty, skipped_missing,
        )
        if kept == 0:
            raise RuntimeError(
                f"Aucune slice valide trouvée dans {self.data_dir}. "
                "Vérifiez le chemin et la structure BraTS."
            )

    # -----------------------------------------------------------------------
    # Chargement d'une slice (avec cache disque)
    # -----------------------------------------------------------------------

    def _load_slice(
        self,
        patient_dir: Path,
        slice_z: int,
        modality: str,
        mod_files: dict[str, str],
    ) -> np.ndarray:
        """
        Charge et retourne une slice 2D (H, W) pour la modalité demandée.
        BUG #8 corrigé : "seg" est maintenant dans le mapping.
        BUG #3 amélioré : utilise mod_files de l'index (pas de scan disque).
        Cache disque : {patient}_{modality}_z{z:03d}.pt
        """
        cache_key  = f"{patient_dir.name}_{modality}_z{slice_z:03d}.pt"
        cache_path = self.cache_dir / cache_key

        if cache_path.exists():
            try:
                return torch.load(cache_path, weights_only=True).numpy()
            except Exception:
                cache_path.unlink(missing_ok=True)  # cache corrompu → regénérer

        # Vérification explicite avant accès au dictionnaire
        if modality not in mod_files:
            raise KeyError(
                f"Modalité '{modality}' absente du dictionnaire mod_files pour "
                f"le patient {patient_dir.name}. "
                f"Modalités disponibles : {list(mod_files.keys())}"
            )

        # Chargement NIfTI
        filename = mod_files[modality]
        nii_path = patient_dir / filename

        vol = nib.load(str(nii_path)).get_fdata()

        if vol.ndim == 4:
            # Format BraTS 4D rare : on prend le premier volume
            vol = vol[:, :, :, 0]

        slice_2d = vol[:, :, slice_z].astype(np.float32)

        # Écriture cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        torch.save(torch.from_numpy(slice_2d), cache_path)

        return slice_2d

    # -----------------------------------------------------------------------
    # Normalisation
    # -----------------------------------------------------------------------

    def _normalize_modality(self, vol: np.ndarray) -> np.ndarray:
        if self.norm_cfg is None or not self.norm_cfg.zscore_per_volume:
            return vol
        return zscore_normalize_volume(
            vol,
            nonzero_only=self.norm_cfg.zscore_nonzero_only,
            clip=self.norm_cfg.clip_zscore,
            clip_value=self.norm_cfg.clip_value,
        )

    # -----------------------------------------------------------------------
    # Interface Dataset
    # -----------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int):
        patient_dir, slice_z, mod_files = self._index[idx]

        # ── Chargement des 4 modalités IRM ──────────────────────────────────
        modalities = []
        for mod in MODALITY_ORDER:
            raw = self._load_slice(patient_dir, slice_z, mod, mod_files)
            raw = self._normalize_modality(raw)
            t   = torch.from_numpy(raw).float().unsqueeze(0)  # (1, H, W)
            t   = center_crop_2d(t, self.image_size, self.image_size)
            modalities.append(t)

        # image : (4, H, W) — 4 modalités empilées
        image = torch.cat(modalities, dim=0)

        # ── Mode test : pas de label ─────────────────────────────────────────
        if self.is_test:
            return image, f"{patient_dir.name}_z{slice_z:03d}"

        # ── Chargement du masque de segmentation ─────────────────────────────
        seg_raw = self._load_slice(patient_dir, slice_z, "seg", mod_files)

        # -----------------------------------------------------------------
        
        # dans la branche `else` (seg_vol.ndim == 3).
        # Le masque BraTS encode : 1=Nécrose, 2=Œdème, 4=Tumeur active
        # → on binarise toute tumeur vs fond.
        # -----------------------------------------------------------------
        if seg_raw.ndim == 3:
            # Format 4D chargé en 3D (H, W, C) — peut arriver si load 4D mal géré
            seg_binary = (
                (seg_raw[..., 0] == 1) |
                (seg_raw[..., 0] == 2) |
                (seg_raw[..., 0] == 4)
            ).astype(np.float32)
        else:
            # Cas normal : seg_raw est (H, W), valeurs entières {0,1,2,4}
            seg_binary = (
                (seg_raw == 1) | (seg_raw == 2) | (seg_raw == 4)
            ).astype(np.float32)  # FIX : était "| (seg_binary == 4)" → NameError

        label = torch.from_numpy(seg_binary).float().unsqueeze(0)  # (1, H, W)
        label = center_crop_2d(label, self.image_size, self.image_size)

        # ── BUG #4 : Augmentation simultanée image + label ───────────────────
        if self.use_augmentation:
            image, label = apply_augmentation(image, label)

        return image, label


# ===========================================================================
# DATALOADER FACTORY
# ===========================================================================

def build_dataloader(
    cfg,
    mode: str = "train",
    shuffle: Optional[bool] = None,
) -> DataLoader:
    data_dir = cfg.paths.train_dir if mode == "train" else cfg.paths.test_dir

    dataset = BraTSDataset(
        data_dir=data_dir,
        mode=mode,
        image_size=cfg.model.image_size,
        norm_cfg=cfg.normalization,
    )

    if shuffle is None:
        shuffle = (mode == "train")

    seed = cfg.train.seed

    return DataLoader(
        dataset,
        batch_size=cfg.hardware.batch_size,
        shuffle=shuffle,
        num_workers=0,  # NIfTI + cache disque → pas de multi-process
        pin_memory=cfg.hardware.pin_memory,
        drop_last=(mode == "train"),
        worker_init_fn=(
            (lambda wid: _worker_init_fn(wid, seed)) if seed >= 0 else None
        ),
    )


# ===========================================================================
# TEST RAPIDE
# ===========================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        from config import get_config_rtx4050
        cfg = get_config_rtx4050()
    except Exception:
        cfg = None

    norm_cfg = cfg.normalization if cfg else None
    ds = BraTSDataset("data/training", image_size=224, norm_cfg=norm_cfg)
    print(f"{len(ds)} slices générées.")
    img, lab = ds[0]
    print(f"Image shape : {img.shape}  dtype={img.dtype}  min={img.min():.2f}  max={img.max():.2f}")
    print(f"Label shape : {lab.shape}  dtype={lab.dtype}  positifs={lab.mean()*100:.2f}%")
    assert img.shape[0] == 4, f"Attendu 4 canaux IRM, reçu {img.shape[0]}"
    assert lab.shape[0] == 1, f"Attendu 1 canal seg,  reçu {lab.shape[0]}"
    print("✓ Dataset OK")