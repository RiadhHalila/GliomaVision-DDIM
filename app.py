
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st

# ── Configuration de la page (doit être le premier appel Streamlit) ──────────
st.set_page_config(
    page_title="GliomaSeg · Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personnalisé : thème médical clair ──────────────────────────────────
st.markdown("""
<style>
    /* Police principale */
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Fond général — blanc cassé */
    .stApp {
        background: #F4F6FA;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #D8E0EE;
    }

    /* Titres avec police monospace pour l'aspect technique */
    h1, h2, h3 {
        font-family: 'Space Mono', monospace !important;
        letter-spacing: -0.02em;
        color: #1A1A2E !important;
    }

    /* Métriques */
    [data-testid="metric-container"] {
        background: #FFFFFF;
        border: 1px solid #D8E0EE;
        border-radius: 8px;
        padding: 12px 16px;
    }
    [data-testid="metric-container"] label {
        color: #2A5EA7 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.72rem !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #1A1A2E !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 1.6rem !important;
    }

    /* Bouton principal */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2A6CC7, #1A4A8A);
        color: #FFFFFF;
        border: 1px solid #1A4A8A;
        border-radius: 6px;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        letter-spacing: 0.05em;
        padding: 0.6rem 1.4rem;
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #3A7CD7, #2A5A9A);
        box-shadow: 0 0 16px rgba(42, 108, 199, 0.25);
    }

    /* Bouton secondaire */
    .stButton > button:not([kind="primary"]) {
        background: #FFFFFF;
        color: #2A5EA7;
        border: 1px solid #D8E0EE;
        border-radius: 6px;
        font-family: 'Space Mono', monospace;
        font-size: 0.8rem;
    }

    /* Sliders */
    [data-testid="stSlider"] label {
        color: #2A5EA7 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.78rem !important;
    }

    /* Selectbox / file uploader */
    [data-testid="stSelectbox"] label,
    [data-testid="stFileUploader"] label {
        color: #2A5EA7 !important;
        font-family: 'Space Mono', monospace !important;
        font-size: 0.78rem !important;
    }

    /* Séparateurs */
    hr {
        border-color: #D8E0EE;
    }

    /* Info/Warning boxes */
    .stAlert {
        border-radius: 6px;
        font-family: 'DM Sans', sans-serif;
    }

    /* Section headers */
    .section-header {
        font-family: 'Space Mono', monospace;
        font-size: 0.7rem;
        color: #2A5EA7;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        border-bottom: 1px solid #D8E0EE;
        padding-bottom: 6px;
        margin-bottom: 12px;
    }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 12px;
        font-family: 'Space Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.06em;
    }
    .badge-ready   { background: #ECFDF5; color: #065F46; border: 1px solid #6EE7B7; }
    .badge-warning { background: #FFFBEB; color: #92400E; border: 1px solid #FCD34D; }
    .badge-error   { background: #FEF2F2; color: #991B1B; border: 1px solid #FCA5A5; }
    .badge-running { background: #EFF6FF; color: #1D4ED8; border: 1px solid #93C5FD; }

    /* Image containers */
    img {
        border-radius: 6px;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #D8E0EE;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

log = logging.getLogger("app")


# ===========================================================================
# SECTION 1 — IMPORTS CONDITIONNELS (robustesse)
# ===========================================================================

def _check_imports() -> dict[str, bool]:
    """Vérifie la disponibilité des dépendances critiques."""
    status = {}
    for pkg in ["nibabel", "torch", "matplotlib", "scipy"]:
        try:
            __import__(pkg)
            status[pkg] = True
        except ImportError:
            status[pkg] = False
    return status


import_status = _check_imports()
missing_pkgs = [k for k, v in import_status.items() if not v]

if missing_pkgs:
    st.error(
        f"**Dépendances manquantes :** `{', '.join(missing_pkgs)}`\n\n"
        f"Installez-les via : `pip install {' '.join(missing_pkgs)}`"
    )
    st.stop()

try:
    from visualizer import (
        compute_tumor_volume_cm3,
        compute_slice_tumor_area_mm2,
        create_4up_grid,
        create_inference_4col_figure,
        create_segmentation_overlay,
        create_uncertainty_heatmap,
        get_axial_slice,
        get_num_slices,
        load_patient_volume,
        normalize_for_display,
        prepare_inference_batch,
        run_single_slice_inference,
    )
except ImportError as e:
    st.error(
        f"**Impossible d'importer visualizer.py :** `{e}`\n\n"
        "Vérifiez que `visualizer.py` est dans le même répertoire que `app.py`."
    )
    st.stop()

try:
    import torch
    from config import get_config_rtx4050
    from sample import load_model_from_checkpoint
    from train import build_scheduler
    INFERENCE_AVAILABLE = True
except ImportError as e:
    INFERENCE_AVAILABLE = False
    _INFERENCE_ERROR = str(e)


# ===========================================================================
# SECTION 2 — CHARGEMENT DU MODÈLE (CACHE)
# ===========================================================================

@st.cache_resource(show_spinner="Chargement du modèle et des poids EMA...")
def load_model_cached(checkpoint_path: str):
    """
    Charge le modèle et le scheduler une seule fois par session.
    @st.cache_resource garantit qu'aucun rechargement n'a lieu lors
    des interactions UI (sliders, boutons).

    Retourne (model, ema, scheduler, cfg) ou (None, None, None, None) si erreur.
    """
    if not INFERENCE_AVAILABLE:
        return None, None, None, None

    try:
        cfg       = get_config_rtx4050()
        scheduler = build_scheduler(cfg)
        model, ema = load_model_from_checkpoint(
            checkpoint_path, cfg, cfg.hardware.device
        )
        model.eval()
        return model, ema, scheduler, cfg
    except FileNotFoundError:
        st.warning(
            f"Checkpoint introuvable : `{checkpoint_path}`\n\n"
            "L'inférence sera désactivée. Seule la visualisation IRM est disponible."
        )
        return None, None, None, None
    except Exception as e:
        st.error(f"Erreur lors du chargement du modèle : `{e}`")
        return None, None, None, None


# ===========================================================================
# SECTION 3 — SESSION STATE
# ===========================================================================

def _init_session_state():
    defaults = {
        "volume_data":     None,
        "inference_result": None,
        "patient_path":    "",
        "checkpoint_path": "checkpoints/ckpt_step_0000900.pt",
        "inference_running": False,
        "slice_z":         77,  # Milieu approximatif des 155 coupes BraTS
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()


# ===========================================================================
# SECTION 4 — SIDEBAR
# ===========================================================================

with st.sidebar:
    # Header
    st.markdown("""
    <div style="padding: 8px 0 16px;">
        <div style="font-family: 'Space Mono', monospace; font-size: 1.1rem;
                    color: #1A1A2E; font-weight: 700; letter-spacing: -0.02em;">
            🧠 GliomaSeg
        </div>
        <div style="font-family: 'DM Sans', sans-serif; font-size: 0.75rem;
                    color: #2A5EA7; margin-top: 2px;">
            DDPM/DDIM · RTX 4050 · BraTS2020
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">📂 Patient</div>', unsafe_allow_html=True)

    uploaded_niis = st.file_uploader(
        "Fichiers NIfTI du patient (.nii.gz)",
        type=["gz", "nii"],
        accept_multiple_files=True,
        help="Sélectionnez les 5 fichiers .nii.gz BraTS du patient (t1, t1ce, t2, flair, seg)",
    )

    col_load, col_clear = st.columns([3, 1])
    with col_load:
        btn_load = st.button("Charger Patient", use_container_width=True)
    with col_clear:
        btn_clear = st.button("✕", help="Vider les données chargées")

    if btn_clear:
        st.session_state.volume_data      = None
        st.session_state.inference_result = None
        st.session_state.patient_path     = ""
        st.rerun()

    if btn_load and uploaded_niis:
        import tempfile, os
        with st.spinner("Lecture des volumes NIfTI..."):
            try:
                # Écriture des fichiers uploadés dans un dossier temporaire
                tmp_dir = tempfile.mkdtemp(prefix="brats_patient_")
                for uf in uploaded_niis:
                    dest = os.path.join(tmp_dir, uf.name)
                    with open(dest, "wb") as f:
                        f.write(uf.getbuffer())

                vol = load_patient_volume(tmp_dir)
                st.session_state.volume_data  = vol
                st.session_state.patient_path = tmp_dir
                st.session_state.inference_result = None
                n = get_num_slices(vol)
                st.session_state.slice_z = n // 2 if n > 1 else 0
                mode_label = " [slice 2D]" if vol.get("is_2d_slice") else f" — {n} coupes"
                st.success(f"Patient **{vol['patient_id']}** chargé{mode_label}")
            except FileNotFoundError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Erreur inattendue : {e}")

    # ── Statut du patient chargé ─────────────────────────────────────────────
    if st.session_state.volume_data:
        vol = st.session_state.volume_data
        n_slices = get_num_slices(vol)
        sp = vol["voxel_spacing"]
        st.markdown(f"""
        <div style="background:#F0F4FF; border:1px solid #D8E0EE; border-radius:6px;
                    padding:10px 12px; font-family:'Space Mono',monospace;
                    font-size:0.72rem; color:#2A5EA7; margin-top:8px;">
            <div style="color:#1A1A2E; font-size:0.8rem; margin-bottom:6px;">
                {vol['patient_id']}
            </div>
            <div>Shape : {vol['shape']}</div>
            <div>Spacing : {sp[0]:.2f} × {sp[1]:.2f} × {sp[2]:.2f} mm</div>
            <div>Coupes : {n_slices}</div>
            <div style="margin-top:4px;">
                Seg GT : {'<span style="color:#065F46">✓</span>' if vol.get('seg') is not None else '<span style="color:#6B7280">Absente</span>'}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(
            '<span class="status-badge badge-warning">Aucun patient chargé</span>',
            unsafe_allow_html=True
        )

    st.markdown("<hr/>", unsafe_allow_html=True)

    # ── Paramètres d'inférence ───────────────────────────────────────────────
    st.markdown('<div class="section-header">⚙️ Inférence</div>', unsafe_allow_html=True)

    uploaded_ckpt = st.file_uploader(
        "Checkpoint du modèle (.pt)",
        type=["pt"],
        help="Fichier .pt sauvegardé par train.py",
    )

    # Sauvegarde du checkpoint uploadé dans un fichier temporaire
    if uploaded_ckpt is not None:
        import tempfile, os
        tmp_ckpt = tempfile.NamedTemporaryFile(
            delete=False, suffix=".pt", prefix="ckpt_"
        )
        tmp_ckpt.write(uploaded_ckpt.getbuffer())
        tmp_ckpt.flush()
        tmp_ckpt.close()
        st.session_state.checkpoint_path = tmp_ckpt.name
        st.markdown(
            f'<span class="status-badge badge-ready">✓ {uploaded_ckpt.name}</span>',
            unsafe_allow_html=True,
        )
    ckpt_path = st.session_state.checkpoint_path

    sampler_type = st.selectbox(
        "Sampler",
        ["ddim", "ddpm"],
        index=0,
        help="DDIM = ×10 plus rapide que DDPM (100 steps vs 1000)",
    )

    num_ensemble = st.slider(
        "Membres de l'ensemble",
        min_value=1, max_value=5, value=3,
        help="3 membres recommandés (cf. config.py). Plus = meilleur Dice, plus lent.",
    )

    dyn_percentile = st.slider(
        "Percentile du seuil dynamique",
        min_value=70, max_value=95, value=85,
        help="Seuil adaptatif BUG #7 : p=85 → top 15% des pixels comme positifs",
    )

    overlay_alpha = st.slider(
        "Opacité de l'overlay",
        min_value=0.1, max_value=0.9, value=0.45, step=0.05,
    )

    if INFERENCE_AVAILABLE:
        st.markdown(
            '<span class="status-badge badge-ready">Inférence disponible</span>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<span class="status-badge badge-error">Inférence indisponible</span>',
            unsafe_allow_html=True
        )
        with st.expander("Détails"):
            st.code(_INFERENCE_ERROR if not INFERENCE_AVAILABLE else "")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # ── Info technique ───────────────────────────────────────────────────────
    with st.expander("Infos techniques"):
        if INFERENCE_AVAILABLE:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            st.code(
                f"Device  : {device}\n"
                f"CUDA    : {torch.version.cuda if torch.cuda.is_available() else 'N/A'}\n"
                f"PyTorch : {torch.__version__}",
                language="text",
            )
            if torch.cuda.is_available():
                free  = (torch.cuda.get_device_properties(0).total_memory
                         - torch.cuda.memory_allocated()) / 1024**2
                total = torch.cuda.get_device_properties(0).total_memory / 1024**2
                st.progress(
                    1.0 - free / total,
                    text=f"VRAM : {total - free:.0f} / {total:.0f} MB",
                )
        else:
            st.info("PyTorch non disponible.")


# ===========================================================================
# SECTION 5 — CONTENU PRINCIPAL
# ===========================================================================

# ── Titre principal ──────────────────────────────────────────────────────────
st.markdown("""
<div style="padding: 4px 0 20px;">
    <h1 style="font-family:'Space Mono',monospace; font-size:1.5rem;
               color:#1A1A2E; margin:0; font-weight:700; letter-spacing:-0.03em;">
        Segmentation des Gliomes · Pipeline de Diffusion
    </h1>
    <div style="font-family:'DM Sans',sans-serif; font-size:0.85rem;
                color:#2A5EA7; margin-top:4px;">
         Denoising Diffusion Probabilistic Models /Denoising Diffusion Implicit Models · BraTS2020 · 
    </div>
</div>
""", unsafe_allow_html=True)

# ── Vérification patient chargé ──────────────────────────────────────────────
if st.session_state.volume_data is None:
    st.markdown("""
    <div style="background:#FFFFFF; border:1px solid #D8E0EE; border-radius:10px;
                padding:40px; text-align:center; margin-top:24px;">
        <div style="font-size:3rem; margin-bottom:16px;">🧠</div>
        <div style="font-family:'Space Mono',monospace; font-size:1rem;
                    color:#1A1A2E; margin-bottom:8px;">
            Aucun patient chargé
        </div>
        <div style="font-family:'DM Sans',sans-serif; font-size:0.85rem;
                    color:#2A5EA7;">
            Déposez les fichiers NIfTI (.nii.gz) du patient dans la barre latérale
            et cliquez sur <strong>Charger Patient</strong>.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Données patient disponibles ──────────────────────────────────────────────
vol       = st.session_state.volume_data
n_slices  = get_num_slices(vol)
is_2d     = vol.get("is_2d_slice", False)

# ── Slider de navigation synchronisé ─────────────────────────────────────────
st.markdown('<div class="section-header">🔬 Exploration Multimodale</div>',
            unsafe_allow_html=True)

if is_2d:
    # Mode slice-2D : une seule coupe disponible, pas de slider
    st.markdown(
        '<span class="status-badge badge-running">'
        '📄 Mode slice 2D — coupe unique pré-extraite</span>',
        unsafe_allow_html=True,
    )
    slice_z = 0
    st.session_state.slice_z = 0
else:
    # Mode volume 3D : slider de navigation complet
    # Sécurité : s'assurer que la valeur sauvegardée est dans les bornes
    saved_z = min(st.session_state.slice_z, n_slices - 1)
    slice_z = st.slider(
        f"Coupe axiale (0 – {n_slices - 1})",
        min_value=0,
        max_value=n_slices - 1,
        value=saved_z,
        key="slice_slider",
        help="Navigation synchronisée à travers les coupes axiales BraTS",
    )
    st.session_state.slice_z = slice_z

# Extraction des coupes courantes (native + version rognée à model_image_size)
# On lit image_size depuis le checkpoint path ou la config par défaut (224)
try:
    from config import get_config_rtx4050 as _cfg_factory
    _model_size = _cfg_factory().model.image_size
except Exception:
    _model_size = 224

current_slices = get_axial_slice(vol, slice_z, model_image_size=_model_size)

# ── Grille 2×2 des 4 modalités ───────────────────────────────────────────────
grid_img = create_4up_grid(current_slices, slice_z, figsize=(10, 10), dpi=100)
st.image(grid_img, use_container_width=True)

st.markdown("<hr/>", unsafe_allow_html=True)


# ===========================================================================
# SECTION 6 — INFÉRENCE
# ===========================================================================

st.markdown('<div class="section-header">🚀 Analyse par Diffusion</div>',
            unsafe_allow_html=True)

col_btn, col_status = st.columns([2, 3])

with col_btn:
    btn_infer = st.button(
        "🔬 Lancer l'Analyse",
        type="primary",
        disabled=(not INFERENCE_AVAILABLE),
        use_container_width=True,
        help="DDIM 100 steps · Ensemble 3 membres · Seuil dynamique p=85",
    )

with col_status:
    if st.session_state.inference_result is not None:
        elapsed = st.session_state.inference_result.get("elapsed_s", 0)
        st.markdown(
            f'<span class="status-badge badge-ready">'
            f'✓ Analyse complète · {elapsed:.1f}s</span>',
            unsafe_allow_html=True
        )
    elif not INFERENCE_AVAILABLE:
        st.markdown(
            '<span class="status-badge badge-error">'
            'Modules d\'inférence indisponibles</span>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<span class="status-badge badge-warning">'
            'En attente · Checkpoint requis</span>',
            unsafe_allow_html=True
        )

# ── Exécution de l'inférence ─────────────────────────────────────────────────
if btn_infer and INFERENCE_AVAILABLE:
    checkpoint_p = st.session_state.checkpoint_path.strip()

    if not Path(checkpoint_p).exists():
        st.error(
            f"Checkpoint introuvable : `{checkpoint_p}`\n\n"
            "Vérifiez le chemin dans la barre latérale."
        )
    else:
        with st.spinner(
            f"Inférence DDIM · {num_ensemble} membres · coupe Z={slice_z}..."
        ):
            try:
                model, ema, scheduler, cfg = load_model_cached(checkpoint_p)

                if model is None:
                    st.error("Le modèle n'a pas pu être chargé. Vérifiez le checkpoint.")
                else:
                    t_start = time.time()

                    image_tensor = prepare_inference_batch(
                        vol, slice_z,
                        image_size=cfg.model.image_size,
                        device=cfg.hardware.device,
                    )

                    result = run_single_slice_inference(
                        model=model,
                        scheduler=scheduler,
                        image_tensor=image_tensor,
                        cfg=cfg,
                        num_ensemble=num_ensemble,
                        sampler_type=sampler_type,
                        dynamic_percentile=dyn_percentile,
                    )
                    result["elapsed_s"] = time.time() - t_start
                    result["slice_z"]   = slice_z

                    st.session_state.inference_result = result
                    st.rerun()

            except Exception as e:
                st.error(f"Erreur durant l'inférence : `{e}`")
                log.exception("Inference error")


# ===========================================================================
# SECTION 7 — RÉSULTATS DE SEGMENTATION
# ===========================================================================

if st.session_state.inference_result is not None:
    result  = st.session_state.inference_result

    # ── Coupes alignées : on utilise les versions _model (rognées à image_size)
    # Si get_axial_slice a été appelé avec model_image_size, ces clés existent.
    # Fallback sur les coupes natives si absent (rétrocompatibilité).
    flair_s  = current_slices.get("flair_model", current_slices.get("flair", np.zeros((224, 224))))
    gt_model = current_slices.get("seg_model",   current_slices.get("seg"))

    # Binarisation GT alignée
    gt_binary = None
    if gt_model is not None:
        gt_binary = ((gt_model == 1) | (gt_model == 2) | (gt_model == 4)).astype(np.uint8)

    st.markdown("<hr/>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-header">📊 Résultats de Segmentation</div>',
        unsafe_allow_html=True
    )

    # ── Métriques chiffrées ───────────────────────────────────────────────────
    pred_mask  = result["pred_mask"]
    vox_sp     = vol["voxel_spacing"]

    area_mm2      = compute_slice_tumor_area_mm2(pred_mask, vox_sp)
    vol_slice_est = area_mm2 * vox_sp[2] / 1000.0   # cm³ (approx monocouche)
    pred_density  = float(pred_mask.mean()) * 100.0

    # Calcul des métriques médicales (alignement requis : rogner gt_binary si besoin)
    metrics_dict: dict | None = None
    if gt_binary is not None:
        # S'assurer que gt_binary et pred_mask ont la même shape
        th_p, tw_p = pred_mask.shape[:2]
        th_g, tw_g = gt_binary.shape[:2]
        if (th_g, tw_g) != (th_p, tw_p):
            from visualizer import center_crop_2d_numpy as _crop
            gt_binary = _crop(gt_binary.astype(np.float32), th_p, tw_p).astype(np.uint8)

        inter = (pred_mask * gt_binary).sum()
        union_dc = pred_mask.sum() + gt_binary.sum()
        dice_val  = float(2.0 * inter / union_dc) if union_dc > 0 else 1.0

        inter_iou = (pred_mask * gt_binary).sum()
        union_iou = ((pred_mask.astype(bool) | gt_binary.astype(bool))).sum()
        iou_val   = float(inter_iou / union_iou) if union_iou > 0 else 1.0

        # HD95 (coût scipy — uniquement si contours non vides)
        hd95_val = float("nan")
        try:
            from scipy.ndimage import binary_erosion
            from scipy.spatial.distance import directed_hausdorff

            def _contour(m):
                return m.astype(bool) & ~binary_erosion(m.astype(bool))

            pc = np.argwhere(_contour(pred_mask))
            tc = np.argwhere(_contour(gt_binary))
            if len(pc) > 0 and len(tc) > 0:
                d1 = directed_hausdorff(pc, tc)[0]
                d2 = directed_hausdorff(tc, pc)[0]
                hd95_val = float(max(d1, d2))
        except Exception:
            pass

        metrics_dict = {
            "dice_binary": dice_val,
            "iou_binary":  iou_val,
            "hd95_binary": hd95_val,
        }

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric(
            "Surface tumorale",
            f"{area_mm2:.1f} mm²",
            help="Nombre de pixels positifs × voxel_spacing² (résolution modèle)",
        )
    with col_m2:
        st.metric(
            "Vol. estimé (coupe)",
            f"{vol_slice_est:.3f} cm³",
            help="Surface × épaisseur de coupe — approximation monocouche",
        )
    with col_m3:
        dice_display = f"{metrics_dict['dice_binary']:.4f}" if metrics_dict else "—"
        st.metric(
            "Dice (coupe)",
            dice_display,
            help="Coefficient Dice entre prédiction et GT sur la coupe courante",
        )
    with col_m4:
        st.metric(
            "Coupe analysée",
            f"Z = {result['slice_z']}",
            help="Index de la coupe axiale lors de l'inférence",
        )

    # ── Figure principale à 4 colonnes ───────────────────────────────────────
    import matplotlib.pyplot as _plt
    import matplotlib as _mpl
    _mpl.use("Agg")

    slice_id = f"slice_0_{result['slice_z']}"

    fig_4col = create_inference_4col_figure(
        flair_slice=flair_s,
        pred_mask=pred_mask,
        uncertainty_map=result["uncertainty"],
        gt_mask=gt_binary,
        slice_id=slice_id,
        metrics=metrics_dict,
        alpha=overlay_alpha,
        figsize=(20, 5),
        dpi=130,
    )
    st.pyplot(fig_4col, use_container_width=True)
    _plt.close(fig_4col)

    # Légende sous la figure
    legend_parts = [
        '<span style="color:#00D4FF">■</span> Prédiction (cyan)',
    ]
    if gt_binary is not None:
        legend_parts.insert(0, '<span style="color:#FF6B35">■</span> Ground Truth (orange)')
    if metrics_dict:
        legend_parts.append(
            f'Dice : <strong>{metrics_dict["dice_binary"]:.4f}</strong> · '
            f'IoU : <strong>{metrics_dict["iou_binary"]:.4f}</strong> · '
            f'HD95 : <strong>{metrics_dict["hd95_binary"]:.2f} px</strong>'
        )

    _legend_html = ' &nbsp;|&nbsp; '.join(legend_parts)
    st.markdown(
        f'<div style="text-align:center; font-family:Space Mono,monospace; '
        f'font-size:0.72rem; color:#2A5EA7; margin-top:4px;">'
        f'{_legend_html}'
        f'</div>',
        unsafe_allow_html=True
    )

    # ── Carte de probabilité brute (repliée) ─────────────────────────────────
    with st.expander("Carte de probabilité brute (sigmoid)"):
        col_prob_a, col_prob_b = st.columns([2, 1])
        with col_prob_a:
            fig_prob, ax_prob = _plt.subplots(figsize=(5, 4), dpi=100)
            fig_prob.patch.set_facecolor("#F8F9FA")
            ax_prob.set_facecolor("#F8F9FA")
            im_prob = ax_prob.imshow(result["pred_prob"], cmap="inferno", interpolation="lanczos")
            ax_prob.set_title("P(tumeur | x)", color="#1A1A2E",
                              fontfamily="monospace", fontsize=10)
            ax_prob.axis("off")
            cb_prob = _plt.colorbar(im_prob, ax=ax_prob, fraction=0.046, pad=0.04, label="Probabilité")
            cb_prob.ax.yaxis.label.set_color("#1A1A2E")
            cb_prob.ax.tick_params(colors="#1A1A2E")
            _plt.tight_layout(pad=0.5)
            st.pyplot(fig_prob)
            _plt.close(fig_prob)
        with col_prob_b:
            unc_max  = float(result["uncertainty"].max())
            unc_mean = float(result["uncertainty"].mean())
            st.markdown(f"""
            <div style="padding-top:16px; text-align:center;">
                <div style="font-family:'Space Mono',monospace; font-size:0.7rem;
                            color:#2A5EA7; text-transform:uppercase; letter-spacing:0.1em;
                            margin-bottom:14px; border-bottom:1px solid #D8E0EE; padding-bottom:6px;">
                    Variance ensemble
                </div>
                <div style="margin-bottom:12px;">
                    <div style="font-family:'Space Mono',monospace; font-size:0.68rem;
                                color:#6B7280; text-transform:uppercase; letter-spacing:0.08em;">Max</div>
                    <div style="font-family:'Space Mono',monospace; font-size:1.4rem;
                                font-weight:700; color:#1A1A2E;">{unc_max:.5f}</div>
                </div>
                <div>
                    <div style="font-family:'Space Mono',monospace; font-size:0.68rem;
                                color:#6B7280; text-transform:uppercase; letter-spacing:0.08em;">Moyenne</div>
                    <div style="font-family:'Space Mono',monospace; font-size:1.4rem;
                                font-weight:700; color:#1A1A2E;">{unc_mean:.5f}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ===========================================================================
# SECTION 8 — INFORMATIONS CLINIQUES ET CONTEXTE
# ===========================================================================

st.markdown("<hr/>", unsafe_allow_html=True)

with st.expander("📋 Contexte Radiogénomique · Pipeline RCL"):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("""
        **Couche 1 · Segmentation (ce pipeline)**
        - Alignement spatial des masques tumoraux
        - Modèle : DDPM/DDIM sur RTX 4050
        -  MSE : **0.00146**
        - Composantes : T1, T1ce, T2, FLAIR → masque binaire
        """)

    with col_b:
        st.markdown("""
        **Couche 2 · Prédiction IDH (cible)**
        - Extraction de features radiomiques sur le masque
        - Prédiction du statut IDH/MGMT depuis les IRM
        - Biais ↓ grâce à la précision de la segmentation
        - Un masque imprécis ≡ bruit spatial → biais systématique
        """)

    with col_c:
        st.markdown("""
        **Perspectives**
        - Segmentation 3D native (`conv_nd(dims=3)`)
        - Loss hybride : MSE + Soft Dice
        - Conditionnement génomique (FiLM + statut IDH)
        - HD95 cible : < 5 mm
        """)


# ===========================================================================
# SECTION 9 — FOOTER
# ===========================================================================

st.markdown("""
<div style="margin-top:48px; padding:20px; border-top:1px solid #D8E0EE;
            font-family:'Space Mono',monospace; font-size:0.65rem;
            color:#9BAAC0; text-align:center; letter-spacing:0.04em;">
    DDPM/DDIM · BraTS2020 · Re-engineering Wolleb et al. 2021 · RTX 4050 6GB · PyTorch 2.x
    &nbsp;|&nbsp;
    Architecture : UNetModel 64ch · Cosine Schedule · EMA 0.9999 · DDIM 100 steps
    &nbsp;|&nbsp;
    Dice 0.9236 · MSE 0.00146
</div>
""", unsafe_allow_html=True)