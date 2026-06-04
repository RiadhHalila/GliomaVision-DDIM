

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import nibabel as nib
import numpy as np
import torch

log = logging.getLogger("visualizer")


# ===========================================================================
# SECTION 1 — CHARGEMENT NIfTI
# ===========================================================================

MODALITY_SUFFIXES = {
    "t1":    ["_t1"],
    "t1ce":  ["_t1ce", "_tce"],
    "t2":    ["_t2"],
    "flair": ["_flair"],
    "seg":   ["_seg"],
}


def _modality_matches(basename: str, suffixes: list[str]) -> bool:
    """
    Détecte si un basename contient l'un des suffixes de modalité.

    Deux passes :
      1. endswith strict  : 'brats_001_flair'       → suffix '_flair' ✓
      2. contains+_       : 'brats_001_flair_080_w' → '_flair_' présent ✓

    Gère les deux conventions BraTS :
      - Standard  : BraTS20_Training_001_flair.nii.gz
      - Étendu    : brats_train_006_flair_080_w.nii.gz  (slices 2D pré-extraites)
    """
    b = basename.lower()
    for suf in suffixes:
        s = suf.lower()
        if b.endswith(s):       # Passe 1 : suffixe strict en fin de nom
            return True
        if (s + "_") in b:      # Passe 2 : suffixe suivi d'un underscore
            return True
    return False


def _ensure_3d(arr: np.ndarray, source: str = "") -> np.ndarray:
    """
    Garantit qu'un tableau est 3D (H, W, D).

    Cas gérés :
      - (H, W)      → (H, W, 1)   : slice 2D pré-extraite (format _080_w)
      - (H, W, D)   → inchangé    : volume 3D standard BraTS
      - (H, W, D, T)→ (H, W, D)   : volume 4D (premier volume temporel)

    L'expansion en (H, W, 1) permet à tout le reste du pipeline (get_axial_slice,
    get_num_slices, prepare_inference_batch) de fonctionner sans modification :
    get_num_slices retourne 1, et slice_z=0 est la seule coupe valide.
    """
    if arr.ndim == 2:
        log.debug("_ensure_3d : %s shape %s → expand à (H,W,1)", source, arr.shape)
        return arr[:, :, np.newaxis]
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4:
        log.debug("_ensure_3d : %s shape 4D %s → slice [:,:,:,0]", source, arr.shape)
        return arr[:, :, :, 0]
    raise ValueError(
        f"_ensure_3d : ndim={arr.ndim} inattendu pour {source}. "
        "Attendu 2, 3 ou 4."
    )


def load_patient_volume(patient_dir: str | Path) -> dict:
    """
    Charge les modalités IRM d'un dossier patient BraTS.

    Compatible avec DEUX formats de données :
      - Volumes 3D   : BraTS20_Training_001_flair.nii.gz  → shape (240, 240, 155)
      - Slices 2D    : brats_train_006_flair_080_w.nii.gz → shape (240, 240) ou (240,240,1)

    Dans les deux cas, le résultat contient des tableaux (H, W, D) :
      - Volumes 3D  : D = nombre de coupes (ex. 155)
      - Slices 2D   : D = 1  (une seule coupe disponible)

    Retourne un dictionnaire :
    {
        "t1":           np.ndarray (H, W, D) float32
        "t1ce":         np.ndarray (H, W, D) float32
        "t2":           np.ndarray (H, W, D) float32
        "flair":        np.ndarray (H, W, D) float32
        "seg":          np.ndarray (H, W, D) uint8 ou None
        "voxel_spacing": tuple (dx, dy, dz) en mm
        "shape":        tuple (H, W, D)
        "affine":       np.ndarray (4,4)
        "patient_id":   str
        "is_2d_slice":  bool  — True si les fichiers sont des slices 2D pré-extraites
    }

    Lève FileNotFoundError si une modalité IRM critique est absente.
    """
    patient_dir = Path(patient_dir).resolve()
    if not patient_dir.is_dir():
        raise FileNotFoundError(f"Dossier patient introuvable : {patient_dir}")

    nii_files = [
        f.name for f in patient_dir.iterdir()
        if f.name.endswith(".nii.gz") or f.name.endswith(".nii")
    ]

    if not nii_files:
        raise FileNotFoundError(
            f"Aucun fichier NIfTI trouvé dans {patient_dir}. "
            "Vérifiez que le dossier contient les fichiers BraTS (.nii.gz)."
        )

    # ── Détection des modalités (robuste aux deux conventions de nommage) ────
    # t1ce testé AVANT t1 pour éviter les faux positifs
    found: dict[str, str] = {}
    for mod in ["t1ce", "flair", "t2", "t1", "seg"]:
        suffixes = MODALITY_SUFFIXES[mod]
        for f in nii_files:
            base = f.lower().replace(".nii.gz", "").replace(".nii", "")
            if _modality_matches(base, suffixes):
                found[mod] = f
                break

    missing = set(MODALITY_SUFFIXES.keys()) - set(found.keys())
    critical_missing = missing - {"seg"}   # seg optionnelle (mode test)
    if critical_missing:
        raise FileNotFoundError(
            f"Modalités IRM manquantes : {critical_missing}. "
            f"Fichiers trouvés : {nii_files}"
        )

    # ── Chargement de FLAIR pour les métadonnées (référence) ────────────────
    ref_path = patient_dir / found["flair"]
    ref_img  = nib.load(str(ref_path))
    affine   = ref_img.affine

    # Voxel spacing : get_zooms() peut retourner 2 ou 3 valeurs selon ndim
    raw_zooms = ref_img.header.get_zooms()
    if len(raw_zooms) >= 3:
        voxel_spacing = (float(raw_zooms[0]), float(raw_zooms[1]), float(raw_zooms[2]))
    else:
        # Fichier 2D : pas de dimension Z dans le header → spacing Z = 1.0 mm
        voxel_spacing = (float(raw_zooms[0]), float(raw_zooms[1]), 1.0)

    result: dict = {
        "patient_id":    patient_dir.name,
        "voxel_spacing": voxel_spacing,
        "affine":        affine,
        "t1":            None,
        "t1ce":          None,
        "t2":            None,
        "flair":         None,
        "seg":           None,
    }

    # ── Chargement + normalisation dimensionnelle des 4 modalités ───────────
    for mod in ["t1", "t1ce", "t2", "flair"]:
        if mod not in found:
            continue
        path = patient_dir / found[mod]
        try:
            raw = nib.load(str(path)).get_fdata(dtype=np.float32)
            result[mod] = _ensure_3d(raw, source=str(path.name))
        except Exception as e:
            raise RuntimeError(
                f"Erreur chargement modalité '{mod}' depuis {path}: {e}"
            ) from e

    # ── Vérification FLAIR (modalité de référence indispensable) ────────────
    if result["flair"] is None:
        raise RuntimeError(
            f"FLAIR introuvable après chargement pour {patient_dir.name}. "
            f"Fichiers : {nii_files}"
        )

    # ── Segmentation GT (optionnelle) ────────────────────────────────────────
    if "seg" in found:
        seg_path = patient_dir / found["seg"]
        try:
            seg_raw = nib.load(str(seg_path)).get_fdata()
            result["seg"] = _ensure_3d(seg_raw, source=str(seg_path.name)).astype(np.uint8)
        except Exception as e:
            log.warning("Impossible de charger la segmentation GT : %s", e)

    result["shape"]      = result["flair"].shape          # (H, W, D) garanti
    result["is_2d_slice"] = (result["shape"][2] == 1)     # True si slice pré-extraite

    log.info(
        "Patient %s chargé : shape=%s voxel_spacing=%s mm%s",
        result["patient_id"], result["shape"], voxel_spacing,
        " [mode slice-2D]" if result["is_2d_slice"] else "",
    )
    return result


# ===========================================================================
# SECTION 2 — NORMALISATION
# ===========================================================================

def zscore_normalize_volume(
    vol: np.ndarray,
    nonzero_only: bool = True,
    clip_value: float = 3.0,
) -> np.ndarray:
    """Z-score sur les voxels non-nuls du volume (fond du crâne = 0)."""
    vol = vol.astype(np.float32)
    mask = (vol > 0) if nonzero_only else np.ones_like(vol, dtype=bool)
    if mask.sum() == 0:
        return vol
    mean, std = vol[mask].mean(), vol[mask].std()
    if std < 1e-8:
        return np.zeros_like(vol)
    norm = (vol - mean) / std
    return np.clip(norm, -clip_value, clip_value).astype(np.float32)


def normalize_for_display(vol_slice: np.ndarray) -> np.ndarray:
    """
    Normalise une coupe 2D dans [0, 1] pour l'affichage matplotlib.
    Utilise les percentiles 1 et 99 pour éviter les artefacts de contraste.
    """
    p_low  = np.percentile(vol_slice, 1)
    p_high = np.percentile(vol_slice, 99)
    if p_high - p_low < 1e-6:
        return np.zeros_like(vol_slice, dtype=np.float32)
    clipped = np.clip(vol_slice, p_low, p_high)
    return ((clipped - p_low) / (p_high - p_low)).astype(np.float32)


def center_crop_2d_numpy(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
   
    h, w = arr.shape[:2]

    # Crop
    if h > target_h:
        s = (h - target_h) // 2
        arr = arr[s:s + target_h, :]
        h = target_h
    if w > target_w:
        s = (w - target_w) // 2
        arr = arr[:, s:s + target_w]
        w = target_w

    # Padding
    ph = max(0, target_h - h)
    pw = max(0, target_w - w)
    if ph > 0 or pw > 0:
        arr = np.pad(
            arr,
            ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)),
            mode="constant",
            constant_values=0,
        )

    return arr


# ===========================================================================
# SECTION 3 — EXTRACTION DE COUPES
# ===========================================================================

def get_axial_slice(
    volume_data: dict,
    slice_z: int,
    model_image_size: Optional[int] = None,
) -> dict[str, np.ndarray]:
  
    # En mode slice-2D, forcer slice_z=0 quelle que soit la valeur du slider
    if volume_data.get("is_2d_slice", False):
        slice_z = 0

    slices: dict[str, np.ndarray] = {}
    for mod in ["t1", "t1ce", "t2", "flair"]:
        vol = volume_data.get(mod)
        if vol is None:
            continue
        raw_slice = vol[:, :, slice_z].astype(np.float32)
        display_slice = normalize_for_display(raw_slice)
        slices[mod] = display_slice

        # Version rognée à la taille du modèle pour les overlays
        if model_image_size is not None:
            slices[f"{mod}_model"] = center_crop_2d_numpy(
                display_slice.copy(), model_image_size, model_image_size
            )

    if volume_data.get("seg") is not None:
        seg_slice = volume_data["seg"][:, :, slice_z]
        slices["seg"] = seg_slice
        if model_image_size is not None:
            slices["seg_model"] = center_crop_2d_numpy(
                seg_slice.astype(np.float32), model_image_size, model_image_size
            ).astype(np.uint8)

    return slices


def get_num_slices(volume_data: dict) -> int:
    """
    Retourne le nombre de coupes axiales du volume.

    Volumes 3D BraTS : retourne D (ex. 155).
    Slices 2D pré-extraites : retourne 1 (une seule coupe disponible).
    """
    shape = volume_data["shape"]
    if len(shape) < 3:
        # Sécurité : ne devrait plus arriver après _ensure_3d, mais par précaution
        return 1
    return shape[2]


# ===========================================================================
# SECTION 4 — CALCUL DU VOLUME TUMORAL
# ===========================================================================

def compute_tumor_volume_cm3(
    mask_3d: np.ndarray,
    voxel_spacing: tuple[float, float, float],
) -> float:
   
    n_voxels = int((mask_3d > 0).sum())
    dx, dy, dz = voxel_spacing
    volume_mm3 = n_voxels * dx * dy * dz
    return volume_mm3 / 1000.0  # mm³ → cm³


def compute_slice_tumor_area_mm2(
    mask_2d: np.ndarray,
    voxel_spacing: tuple[float, float, float],
    native_shape: Optional[tuple[int, int]] = None,
    model_image_size: Optional[int] = None,
) -> float:
    n_pixels = int((mask_2d > 0).sum())
    dx, dy = voxel_spacing[0], voxel_spacing[1]
    return float(n_pixels * dx * dy)


# ===========================================================================
# SECTION 5 — PRÉPARATION DU BATCH POUR L'INFÉRENCE
# ===========================================================================

def prepare_inference_batch(
    volume_data: dict,
    slice_z: int,
    image_size: int = 224,
    device: str = "cpu",
) -> torch.Tensor:
    import torch.nn.functional as F

    modalities = []
    for mod in ["t1", "t1ce", "t2", "flair"]:
        vol = volume_data.get(mod)
        if vol is None:
            raise ValueError(f"Modalité {mod} absente du volume chargé.")

        # Z-score sur le volume 3D (cohérent avec zscore_per_volume=True dans config.py)
        vol_norm = zscore_normalize_volume(vol, nonzero_only=True, clip_value=3.0)
        raw_slice = vol_norm[:, :, slice_z]

        t = torch.from_numpy(raw_slice).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # Center crop/pad à image_size (même logique que dataset.center_crop_2d)
        _, _, h, w = t.shape
        if h > image_size:
            s = (h - image_size) // 2
            t = t[:, :, s:s + image_size, :]
            h = image_size
        if w > image_size:
            s = (w - image_size) // 2
            t = t[:, :, :, s:s + image_size]
            w = image_size
        ph = max(0, image_size - h)
        pw = max(0, image_size - w)
        if ph > 0 or pw > 0:
            t = F.pad(t, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=0.0)

        modalities.append(t.squeeze(0))  # (1, H, W)

    image_tensor = torch.cat(modalities, dim=0).unsqueeze(0)  # (1, 4, H, W)
    return image_tensor.to(device)


# ===========================================================================
# SECTION 6 — OVERLAYS MATPLOTLIB → NUMPY RGB
# ===========================================================================

def create_segmentation_overlay(
    flair_slice: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    alpha: float = 0.45,
    pred_color: str = "#00D4FF",
    gt_color: str = "#FF6B35",
    figsize: tuple = (5, 5),
    dpi: int = 120,
) -> np.ndarray:
    """
    Génère un overlay FLAIR + masque de prédiction (+ GT optionnel).

    Retourne un np.ndarray (H_px, W_px, 3) uint8 prêt pour st.image().
    """
    # ── Alignement spatial CRITIQUE ─────────────────────────────────────────
    # pred_mask est en model_image_size (ex. 224×224).
    # flair_slice peut être en résolution native (ex. 240×240).
    # → rogner flair_slice à la taille du masque prédit.
    th, tw = pred_mask.shape[:2]
    flair_aligned = center_crop_2d_numpy(flair_slice, th, tw)

    # Idem pour gt_mask si présent
    if gt_mask is not None:
        gt_aligned = center_crop_2d_numpy(gt_mask.astype(np.float32), th, tw).astype(np.uint8)
    else:
        gt_aligned = None

    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    ax.imshow(flair_aligned, cmap="gray", interpolation="lanczos")

    if gt_aligned is not None and gt_aligned.sum() > 0:
        gt_rgb = np.zeros((*gt_aligned.shape, 4), dtype=np.float32)
        r, g, b = mcolors.to_rgb(gt_color)
        gt_rgb[gt_aligned > 0] = [r, g, b, alpha]
        ax.imshow(gt_rgb, interpolation="none")

    if pred_mask is not None and pred_mask.sum() > 0:
        pred_rgb = np.zeros((*pred_mask.shape, 4), dtype=np.float32)
        r, g, b = mcolors.to_rgb(pred_color)
        pred_rgb[pred_mask > 0] = [r, g, b, min(alpha * 1.2, 0.9)]
        ax.imshow(pred_rgb, interpolation="none")

    ax.axis("off")
    plt.tight_layout(pad=0)

    fig.canvas.draw()
    buf_rgba = np.asarray(fig.canvas.buffer_rgba())
    buf = buf_rgba[..., :3]
    plt.close(fig)
    return buf


def create_uncertainty_heatmap(
    uncertainty_map: np.ndarray,
    flair_slice: Optional[np.ndarray] = None,
    alpha: float = 0.7,
    colormap: str = "plasma",
    figsize: tuple = (5, 5),
    dpi: int = 120,
) -> np.ndarray:
    """
    Génère une heatmap de la carte d'incertitude (variance de l'ensemble).

  

    Retourne un np.ndarray (H_px, W_px, 3) uint8.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    if flair_slice is not None:
        th, tw = uncertainty_map.shape[:2]
        flair_aligned = center_crop_2d_numpy(flair_slice, th, tw)
        ax.imshow(flair_aligned, cmap="gray", interpolation="lanczos", alpha=0.5)

    # Normalisation de la variance
    unc_norm = uncertainty_map.astype(np.float32)
    u_max = unc_norm.max()
    if u_max > 1e-8:
        unc_norm = unc_norm / u_max

    im = ax.imshow(unc_norm, cmap=colormap, interpolation="lanczos", alpha=alpha, vmin=0, vmax=1)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Incertitude normalisée")
    cb.ax.yaxis.label.set_color("#1A1A2E")
    cb.ax.tick_params(colors="#1A1A2E")
    ax.axis("off")
    plt.tight_layout(pad=0)

    fig.canvas.draw()
    buf_rgba = np.asarray(fig.canvas.buffer_rgba())
    buf = buf_rgba[..., :3]
    plt.close(fig)
    return buf


def create_inference_4col_figure(
    flair_slice: np.ndarray,
    pred_mask: np.ndarray,
    uncertainty_map: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
    slice_id: str = "slice_0_0",
    metrics: Optional[dict] = None,
    alpha: float = 0.45,
    figsize: tuple = (20, 5),
    dpi: int = 130,
) -> plt.Figure:
    """
    Génère la figure de résultats à 4 colonnes, identique au format
    ``plot_inference_grid`` de sample.py, destinée au dashboard Streamlit.

    Colonnes
    --------
    1. IRM FLAIR brute (fond gris)
    2. Ground Truth — masque rouge semi-transparent sur FLAIR (si disponible)
    3. Prédiction — masque bleu cyan semi-transparent sur FLAIR
       + encadré de métriques (dice, iou, hd95) en bas à droite si fourni
    4. Carte d'incertitude (variance ensemble) colormap plasma + colorbar

    Alignement spatial
    ------------------
    Toutes les coupes sont rognées à la taille de pred_mask (model_image_size)
    via center_crop_2d_numpy avant tout affichage, pour éviter le bave overlay.

    Paramètres
    ----------
    flair_slice    : (H_native, W_native) float32 [0,1] — coupe normalisée
    pred_mask      : (H_model, W_model)   uint8         — masque binaire prédit
    uncertainty_map: (H_model, W_model)   float32       — variance ensemble
    gt_mask        : (H_native, W_native) uint8 ou None — masque GT (optionnel)
    slice_id       : identifiant textuel de la coupe (titre de la figure)
    metrics        : dict avec clés dice_binary, iou_binary, hd95_binary (optionnel)
    alpha          : transparence des overlays de masques
    figsize        : taille de la figure en pouces (largeur × hauteur)
    dpi            : résolution de rendu

    Retourne
    --------
    plt.Figure — à passer directement à st.pyplot() ou savefig().
    """
    # ── 0. Alignement : rogner toutes les coupes à la taille du masque prédit ──
    th, tw = pred_mask.shape[:2]
    flair_aligned = center_crop_2d_numpy(flair_slice, th, tw)

    if gt_mask is not None:
        gt_aligned = center_crop_2d_numpy(
            gt_mask.astype(np.float32), th, tw
        ).astype(np.uint8)
    else:
        gt_aligned = None

    # Normalisation de la variance
    unc_norm = uncertainty_map.astype(np.float32)
    u_max = unc_norm.max()
    if u_max > 1e-8:
        unc_norm = unc_norm / u_max

    # ── 1. Création de la figure ─────────────────────────────────────────────
    fig, axes = plt.subplots(1, 4, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#F8F9FA")
    for ax in axes:
        ax.set_facecolor("#F8F9FA")

    # ── Colonne 1 : FLAIR brute ──────────────────────────────────────────────
    axes[0].imshow(flair_aligned, cmap="gray", interpolation="lanczos")
    axes[0].set_title("IRM · FLAIR", color="#1A1A2E",
                      fontfamily="monospace", fontsize=10, pad=6)
    axes[0].axis("off")

    # ── Colonne 2 : Ground Truth ─────────────────────────────────────────────
    axes[1].imshow(flair_aligned, cmap="gray", interpolation="lanczos")
    if gt_aligned is not None and gt_aligned.sum() > 0:
        gt_rgba = np.zeros((th, tw, 4), dtype=np.float32)
        gt_rgba[gt_aligned > 0] = [1.0, 0.25, 0.0, alpha * 1.1]   # rouge orangé
        axes[1].imshow(gt_rgba, interpolation="none")
        axes[1].set_title("Ground Truth", color="#C0390B",
                          fontfamily="monospace", fontsize=10, pad=6)
    else:
        axes[1].text(
            0.5, 0.5, "GT non\ndisponible",
            ha="center", va="center", color="#6B7280",
            fontsize=9, fontfamily="monospace",
            transform=axes[1].transAxes,
        )
        axes[1].set_title("Ground Truth", color="#6B7280",
                          fontfamily="monospace", fontsize=10, pad=6)
    axes[1].axis("off")

    # ── Colonne 3 : Prédiction + boîte métriques ─────────────────────────────
    axes[2].imshow(flair_aligned, cmap="gray", interpolation="lanczos")
    if pred_mask.sum() > 0:
        pred_rgba = np.zeros((th, tw, 4), dtype=np.float32)
        pred_rgba[pred_mask > 0] = [0.0, 0.83, 1.0, min(alpha * 1.2, 0.88)]  # cyan
        axes[2].imshow(pred_rgba, interpolation="none")
    axes[2].set_title("Prédiction", color="#0077AA",
                      fontfamily="monospace", fontsize=10, pad=6)
    axes[2].axis("off")

    # Boîte de métriques (bas-droite de la colonne Prédiction)
    if metrics:
        dice = metrics.get("dice_binary", metrics.get("dice_mean", float("nan")))
        iou  = metrics.get("iou_binary",  metrics.get("iou_mean",  float("nan")))
        hd95 = metrics.get("hd95_binary", metrics.get("hd95_mean", float("nan")))
        metrics_text = (
            f"Dice  : {dice:.4f}\n"
            f"IoU   : {iou:.4f}\n"
            f"HD95  : {hd95:.2f} px"
        )
        axes[2].text(
            0.97, 0.03, metrics_text,
            transform=axes[2].transAxes,
            ha="right", va="bottom",
            fontsize=8.5, fontfamily="monospace",
            color="#1A1A2E",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="#FFFFFF",
                edgecolor="#2A6CC7",
                alpha=0.94,
                linewidth=1.2,
            ),
        )

    # ── Colonne 4 : Incertitude ──────────────────────────────────────────────
    im = axes[3].imshow(
        unc_norm, cmap="inferno", interpolation="lanczos",
        vmin=0, vmax=1,
    )
    axes[3].set_title("Incertitude · Variance", color="#9B2C2C",
                      fontfamily="monospace", fontsize=10, pad=6)
    axes[3].axis("off")
    cb = plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04,
                      label="Variance normalisée")
    cb.ax.yaxis.label.set_color("#1A1A2E")
    cb.ax.tick_params(colors="#1A1A2E")

    # ── Titre global ──────────────────────────────────────────────────────────
    fig.suptitle(
        f"Analyse diffusion · Slice : {slice_id}",
        color="#1A1A2E",
        fontfamily="monospace",
        fontsize=12,
        y=1.01,
    )

    plt.tight_layout(rect=[0, 0, 1, 1])
    return fig


def create_4up_grid(
    slices: dict[str, np.ndarray],
    slice_z: int,
    figsize: tuple = (10, 10),
    dpi: int = 110,
) -> np.ndarray:
    """
    Génère une grille 2×2 des 4 modalités IRM pour une coupe donnée.

    Retourne un np.ndarray (H_px, W_px, 3) uint8.
    """
    modality_labels = {
        "t1":    "T1",
        "t1ce":  "T1ce (Gadolinium)",
        "t2":    "T2",
        "flair": "FLAIR",
    }
    mods = ["t1", "t1ce", "t2", "flair"]

    fig, axes = plt.subplots(2, 2, figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("#F8F9FA")

    for ax, mod in zip(axes.flat, mods):
        ax.set_facecolor("#F8F9FA")
        data = slices.get(mod)
        if data is not None:
            ax.imshow(data, cmap="gray", interpolation="lanczos")
            ax.set_title(
                modality_labels[mod],
                color="#1A1A2E",
                fontsize=11,
                fontfamily="monospace",
                pad=6,
            )
        else:
            ax.text(0.5, 0.5, f"{mod.upper()}\nAbsent",
                    ha="center", va="center", color="#555", transform=ax.transAxes)
        ax.axis("off")

    fig.suptitle(
        f"Coupe axiale Z = {slice_z}",
        color="#1A1A2E",
        fontsize=13,
        fontfamily="monospace",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    fig.canvas.draw()
    # Récupère le buffer en RGBA et ne garde que les 3 canaux RGB
    buf_rgba = np.asarray(fig.canvas.buffer_rgba())
    buf = buf_rgba[..., :3]
    plt.close(fig)
    return buf


# ===========================================================================
# SECTION 7 — INTERFACE VERS L'INFÉRENCE (wrappers)
# ===========================================================================

def run_single_slice_inference(
    model,
    scheduler,
    image_tensor: torch.Tensor,
    cfg,
    num_ensemble: int = 3,
    sampler_type: str = "ddim",
    dynamic_percentile: float = 85.0,
) -> dict:
    """
    Lance l'inférence sur un tenseur de coupe unique (1, 4, H, W).

    Wrapper autour de EnsembleSampler + postprocess_prediction (sample.py).
    Retourne :
    {
        "pred_prob"  : np.ndarray (H, W) — probabilités brutes [0,1]
        "pred_mask"  : np.ndarray (H, W) — masque binaire uint8
        "uncertainty": np.ndarray (H, W) — carte de variance
    }
    """
    # Import local pour éviter les dépendances circulaires
    from sample import (
        DDIMSampler,
        DDPMSampler,
        EnsembleSampler,
        postprocess_prediction,
    )

    device = cfg.hardware.device
    image_tensor = image_tensor.to(device)

    if sampler_type == "ddim":
        base_sampler = DDIMSampler(scheduler, model, cfg, eta=0.0)
    else:
        base_sampler = DDPMSampler(scheduler, model, cfg)

    ensemble = EnsembleSampler(base_sampler, num_ensemble=num_ensemble)

    with torch.no_grad():
        final_pred, uncertainty, _ = ensemble.sample(image_tensor)

    pred_mask = postprocess_prediction(
        final_pred,
        use_dynamic_threshold=True,
        dynamic_percentile=dynamic_percentile,
        cleanup=True,
        min_component_size=50,
    )

    return {
        "pred_prob":   torch.sigmoid(final_pred)[0, 0].cpu().numpy(),
        "pred_mask":   pred_mask[0],
        "uncertainty": uncertainty[0, 0].cpu().numpy(),
    }