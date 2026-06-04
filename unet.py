
from __future__ import annotations

import argparse
import logging
import math
from abc import abstractmethod
from typing import Optional, Sequence

import torch
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as th_checkpoint

log = logging.getLogger("unet")


# ===========================================================================
# SECTION 1 — PRIMITIVES UTILITAIRES
# ===========================================================================

class GroupNorm32(nn.GroupNorm):

    def forward(self, x: th.Tensor) -> th.Tensor:
        input_dtype = x.dtype          # sauvegarder avant cast
        return super().forward(x.float()).to(input_dtype)


def normalization(channels: int, num_groups: int = 32) -> GroupNorm32:
    # Trouver le plus grand diviseur de channels qui soit ≤ num_groups
    g = num_groups
    while g > 1 and channels % g != 0:
        g -= 1
    return GroupNorm32(g, channels)


def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.detach().zero_()
    return module


# ---------------------------------------------------------------------------
# Convolutions N-dimensionnelles (1D / 2D / 3D)
# Conservé pour compatibilité future (ex: volumes 3D BraTS)
# ---------------------------------------------------------------------------

def conv_nd(dims: int, *args, **kwargs) -> nn.Module:
    """Crée une convolution 1D, 2D ou 3D."""
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"dims non supporté : {dims} (attendu 1, 2 ou 3)")


def avg_pool_nd(dims: int, *args, **kwargs) -> nn.Module:
    """Crée un average pooling 1D, 2D ou 3D."""
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    elif dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    elif dims == 3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"dims non supporté : {dims}")


# ===========================================================================
# SECTION 2 — ENCODAGE SINUSOÏDAL DU PAS DE TEMPS
# ===========================================================================

def timestep_embedding(timesteps: th.Tensor, dim: int, max_period: int = 10000) -> th.Tensor:
    half = dim // 2
    # Fréquences géométriquement espacées sur [1, 1/max_period]
    freqs = th.exp(
        -math.log(max_period)
        * th.arange(start=0, end=half, dtype=th.float32)
        / half
    ).to(device=timesteps.device)

    # Produit externe : (N, 1) * (1, half) → (N, half)
    args = timesteps[:, None].float() * freqs[None]

    # Concat cosinus + sinus → (N, dim) ou (N, dim+1) si dim impair
    embedding = th.cat([th.cos(args), th.sin(args)], dim=-1)

    if dim % 2:
        # Padding d'un zéro pour les dimensions impaires
        embedding = th.cat([embedding, th.zeros_like(embedding[:, :1])], dim=-1)

    return embedding  # (N, dim), float32


# ===========================================================================
# SECTION 3 — GRADIENT CHECKPOINTING (PyTorch 2.x natif)
# ===========================================================================

def maybe_checkpoint(
    func,
    inputs: tuple,
    params,   # non utilisé — conservé pour compatibilité API avec l'original
    use_checkpoint: bool,
):
    """
    Wrapper de gradient checkpointing compatible PyTorch 2.x.
    PyTorch 2.x a intégré le checkpointing natif, plus stable et performant
    """
    if use_checkpoint:
        # use_reentrant=False : mode recommandé PyTorch 2.x
        # Évite les bugs avec AMP et torch.compile
        return th_checkpoint(func, *inputs, use_reentrant=False)  # fp32 uniquement
    return func(*inputs)


# ===========================================================================
# SECTION 4 — BLOCS DE BASE
# ===========================================================================

class TimestepBlock(nn.Module):
    """
    Interface abstraite pour les modules dont le forward accepte
    un embedding de pas de temps en second argument.
    Permet à TimestepEmbedSequential de router correctement les appels.
    """

    @abstractmethod
    def forward(self, x: th.Tensor, emb: th.Tensor) -> th.Tensor:
        """x : feature map, emb : time embedding."""


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
 

    def forward(self, x: th.Tensor, emb: th.Tensor) -> th.Tensor:
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


# ---------------------------------------------------------------------------
# Up/Downsample
# ---------------------------------------------------------------------------

class Upsample(nn.Module):
    

    def __init__(
        self,
        channels: int,
        use_conv: bool,
        dims: int = 2,
        out_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.channels     = channels
        self.out_channels = out_channels or channels
        self.use_conv     = use_conv
        self.dims         = dims

        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x: th.Tensor) -> th.Tensor:
        assert x.shape[1] == self.channels, (
            f"Upsample attend {self.channels} canaux, reçu {x.shape[1]}"
        )
        if self.dims == 3:
            # Volume 3D : upscale uniquement sur H et W (pas sur D)
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode="nearest"
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode="nearest")

        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """
    Downsampling ×2 par convolution stridée (si use_conv=True)
    ou average pooling (si use_conv=False).

    Convolution stridée préférée : apprend où sous-échantillonner,
    contrairement au pooling qui perd de l'information uniformément.
    """

    def __init__(
        self,
        channels: int,
        use_conv: bool,
        dims: int = 2,
        out_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.channels     = channels
        self.out_channels = out_channels or channels
        self.use_conv     = use_conv
        self.dims         = dims

        stride = 2 if dims != 3 else (1, 2, 2)  # 3D : stride uniquement H,W
        if use_conv:
            self.op = conv_nd(
                dims, self.channels, self.out_channels, 3, stride=stride, padding=1
            )
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x: th.Tensor) -> th.Tensor:
        assert x.shape[1] == self.channels
        return self.op(x)


# ===========================================================================
# SECTION 5 — BLOC RÉSIDUEL AVEC INJECTION DE L'EMBEDDING TEMPOREL
# ===========================================================================

class ResBlock(TimestepBlock):
    """
    Bloc résiduel conditionné sur le pas de temps t.

    Architecture (FiLM — Feature-wise Linear Modulation) :
    ┌─────────────────────────────────────────────────────┐
    │  x ──► GroupNorm ──► SiLU ──► Conv3×3              │
    │                                    │                │
    │  emb ──► SiLU ──► Linear ──► (scale, shift)        │
    │                                    │                │
    │                   out_norm(h) * (1 + scale) + shift │
    │                         ──► SiLU ──► Dropout        │
    │                         ──► Conv3×3 (zeros init)    │
    │                                    │                │
    │  skip_connection(x) ───────────────┘                │
    └─────────────────────────────────────────────────────┘

    Pourquoi FiLM (use_scale_shift_norm=True) ?
      L'embedding temporel t module dynamiquement la normalisation de
      chaque feature map : scale et shift dépendent de t, permettant
      au modèle d'adapter son comportement selon le niveau de bruit.
      Plus expressif qu'une simple addition (mode additif par défaut).

    Paramètres
    ----------
    channels         : canaux d'entrée.
    emb_channels     : dimension de l'embedding temporel (model_channels × 4).
    dropout          : taux de dropout dans les out_layers.
    out_channels     : canaux de sortie (= channels si None).
    use_conv         : si True et out_channels ≠ channels, skip via Conv3×3
                       (sinon Conv1×1 moins coûteux).
    use_scale_shift_norm : active FiLM (fortement recommandé).
    dims             : 2 pour 2D, 3 pour 3D.
    use_checkpoint   : active le gradient checkpointing sur ce bloc.
    up / down        : intègre un Upsample ou Downsample dans le bloc.
    """

    def __init__(
        self,
        channels: int,
        emb_channels: int,
        dropout: float,
        out_channels: Optional[int] = None,
        use_conv: bool = False,
        use_scale_shift_norm: bool = False,
        dims: int = 2,
        use_checkpoint: bool = False,
        up: bool = False,
        down: bool = False,
    ) -> None:
        super().__init__()
        self.channels            = channels
        self.emb_channels        = emb_channels
        self.dropout             = dropout
        self.out_channels        = out_channels or channels
        self.use_conv            = use_conv
        self.use_checkpoint      = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        # ── Branche principale (in_layers) ──────────────────────────────────
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        # ── Gestion up/down intégrée ─────────────────────────────────────────
        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, use_conv=False, dims=dims)
            self.x_upd = Upsample(channels, use_conv=False, dims=dims)
        elif down:
            self.h_upd = Downsample(channels, use_conv=False, dims=dims)
            self.x_upd = Downsample(channels, use_conv=False, dims=dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        # ── Projection de l'embedding temporel → (scale, shift) ou offset ──
        # FiLM : 2 × out_channels pour avoir scale et shift séparés
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )

        # ── Branche de sortie (out_layers) ──────────────────────────────────
        # La dernière conv est initialisée à zéro : au début de l'entraînement,
        # le bloc se comporte comme une identité pure (skip connection active).
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        # ── Skip connection ──────────────────────────────────────────────────
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            # Conv3×3 : préserve l'information spatiale au changement de canaux
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            # Conv1×1 : plus rapide, suffisant pour adapter les canaux
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x: th.Tensor, emb: th.Tensor) -> th.Tensor:
        return maybe_checkpoint(
            self._forward, (x, emb), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x: th.Tensor, emb: th.Tensor) -> th.Tensor:
        # ── Chemin principal ─────────────────────────────────────────────────
        if self.updown:
            # Normalisation + activation sans la dernière conv (updown séparé)
            in_rest = self.in_layers[:-1]  # GroupNorm + SiLU
            in_conv = self.in_layers[-1]   # Conv3×3
            h = in_rest(x)
            h = self.h_upd(h)             # up ou down sur h
            x = self.x_upd(x)            # up ou down sur le skip
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        # ── Injection de l'embedding temporel ───────────────────────────────
        # emb_out : (N, out_channels) ou (N, 2*out_channels)
        emb_out = self.emb_layers(emb).to(h.dtype)

        # Ajout de dimensions spatiales pour le broadcasting : (N, C) → (N, C, 1, 1)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            # FiLM : sépare scale et shift
            out_norm = self.out_layers[0]   # GroupNorm
            out_rest = self.out_layers[1:]  # SiLU + Dropout + Conv
            scale, shift = th.chunk(emb_out, 2, dim=1)
            # Modulation : norm(h) * (1 + scale) + shift
            # Le "+1" dans scale : initialisation neutre (scale≈0 en début)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            # Mode additif simple : l'embedding est ajouté après in_layers
            h = h + emb_out
            h = self.out_layers(h)

        return self.skip_connection(x) + h


# ===========================================================================
# SECTION 6 — BLOC D'ATTENTION (QKV Self-Attention)
# ===========================================================================

class QKVAttention(nn.Module):
    """
    Self-attention multi-têtes sur les positions spatiales.

    Entrée : (N, C, H, W) → reshape → (N, C, H*W) → QKV attention → reshape

    Complexité : O((H*W)²) en mémoire → appliqué UNIQUEMENT aux
    résolutions basses (typiquement 14×14 ou 7×7 sur image 224×224).
    À résolution 224×224 complet, ce serait 224²×224² = 2.5 milliards
    d'éléments dans la matrice d'attention → OOM immédiat.

    Pourquoi QKV en 1×1 conv ?
      Traite H*W positions comme une séquence, avec C comme dimension
      de feature. La conv1D sur la dimension temporelle (H*W flattened)
      est équivalente à une projection linéaire appliquée à chaque position.
    """

    def __init__(self, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv: th.Tensor) -> th.Tensor:
        """
        Paramètre
        ---------
        qkv : (N, 3*H*C, T) — Q, K, V concaténés, T = H*W positions.

        Retourne
        --------
        (N, H*C, T) — sortie après attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0, (
            f"width={width} non divisible par 3*n_heads={3*self.n_heads}"
        )
        ch = width // (3 * self.n_heads)  # canaux par tête

        # Split Q, K, V sur la dimension des canaux
        q, k, v = qkv.chunk(3, dim=1)

        # Reshape pour multi-têtes : (N, n_heads*ch, T) → (N*n_heads, ch, T)
        scale = 1.0 / math.sqrt(math.sqrt(ch))  # √(√ch) = ch^(1/4) pour stabilité fp16

        # Produit Q·Kᵀ avec mise à l'échelle avant le produit (plus stable fp16)
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )
        # Softmax en fp32 pour la stabilité numérique, retour au dtype d'entrée
        weight = th.softmax(weight.float(), dim=-1).to(qkv.dtype)

        # Pondération de V : (N*n_heads, T, T) × (N*n_heads, ch, T) → (N*n_heads, ch, T)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)  # (N, n_heads*ch, T)


class AttentionBlock(nn.Module):
    """
    Bloc d'attention spatiale (Self-Attention sur H×W positions).

    Placé après certains ResBlocks dans l'encodeur, le goulot d'étranglement,
    et le décodeur. Activé uniquement aux résolutions basses pour économiser
    la VRAM (paramètre attention_resolutions dans ModelConfig).

    Architecture :
    ┌─────────────────────────────────────────────────────┐
    │  x ──► GroupNorm ──► reshape (N,C,HW)               │
    │           ──► Conv1D QKV (C → 3C)                   │
    │           ──► QKVAttention (multi-têtes)             │
    │           ──► Conv1D proj_out (C → C, zeros init)   │
    │           ──► reshape (N,C,H,W)                      │
    │           ──► + x (résiduelle)                       │
    └─────────────────────────────────────────────────────┘

    Paramètres
    ----------
    channels         : dimension des features en entrée/sortie.
    num_heads        : nombre de têtes d'attention.
    num_head_channels: si ≥ 0, déduit num_heads = channels // num_head_channels.
                       Prioritaire sur num_heads si spécifié (≥ 0).
    use_checkpoint   : gradient checkpointing sur ce bloc.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 1,
        num_head_channels: int = -1,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.channels       = channels
        self.use_checkpoint = use_checkpoint

        if num_head_channels >= 0:
            assert channels % num_head_channels == 0, (
                f"channels={channels} non divisible par num_head_channels={num_head_channels}"
            )
            self.num_heads = channels // num_head_channels
        else:
            self.num_heads = num_heads

        self.norm     = normalization(channels)
        # Projection Q, K, V simultanée : 3× les canaux
        self.qkv      = nn.Conv1d(channels, channels * 3, kernel_size=1)
        self.attention = QKVAttention(self.num_heads)
        # Projection de sortie initialisée à zéro (identité au début)
        self.proj_out = zero_module(nn.Conv1d(channels, channels, kernel_size=1))

    def forward(self, x: th.Tensor) -> th.Tensor:
        # Le gradient checkpointing avec PyTorch 2.x requiert que tous
        # les tenseurs du forward passent explicitement en argument.
        # On utilise une lambda pour capturer self.
        return maybe_checkpoint(
            self._forward, (x,), self.parameters(), self.use_checkpoint
        )

    def _forward(self, x: th.Tensor) -> th.Tensor:
        b, c, *spatial = x.shape          # (N, C, H, W) ou (N, C, H*W)
        x_flat = x.reshape(b, c, -1)      # (N, C, T) avec T = H*W

        qkv = self.qkv(self.norm(x_flat)) # (N, 3C, T)
        h   = self.attention(qkv)         # (N, C, T)
        h   = self.proj_out(h)            # (N, C, T) — zeros init

        # Résiduelle + reshape vers la forme spatiale d'origine
        return (x_flat + h).reshape(b, c, *spatial)


# ===========================================================================
# SECTION 7 — U-NET PRINCIPAL
# ===========================================================================

class UNetModel(nn.Module):
    """
    U-Net de diffusion conditionné sur le pas de temps t.

    Vue d'ensemble de l'architecture pour image_size=224, num_channels=64 :

    INPUT (N, 5, 224, 224)
      │
      ▼ Conv3×3 → (N, 64, 224, 224)
      │
    ┌─ ENCODEUR ──────────────────────────────────────────────────────────┐
    │  Level 0 : ch=64   — 2× ResBlock                  → 224×224        │
    │  Level 0 → 1 : Downsample ×2                       → 112×112       │
    │  Level 1 : ch=128  — 2× ResBlock                  → 112×112        │
    │  Level 1 → 2 : Downsample ×2                       → 56×56         │
    │  Level 2 : ch=256  — 2× ResBlock                  → 56×56          │
    │  Level 2 → 3 : Downsample ×2                       → 28×28         │
    │  Level 3 : ch=256  — 2× ResBlock + AttentionBlock → 28×28          │
    │  Level 3 → 4 : Downsample ×2                       → 14×14         │
    │  Level 4 : ch=512  — 2× ResBlock + AttentionBlock → 14×14   ← VRAM │
    └─────────────────────────────────────────────────────────────────────┘
      │
    ┌─ GOULOT D'ÉTRANGLEMENT (BOTTLENECK) ───────────────────────────────┐
    │  ResBlock + AttentionBlock + ResBlock → 14×14 (ou 7×7)             │
    └─────────────────────────────────────────────────────────────────────┘
      │
    ┌─ DÉCODEUR (skip connections depuis l'encodeur) ─────────────────────┐
    │  Level 4 : Upsample + 3× ResBlock + AttentionBlock → 28×28         │
    │  Level 3 : Upsample + 3× ResBlock + AttentionBlock → 56×56         │
    │  Level 2 : Upsample + 3× ResBlock                 → 112×112        │
    │  Level 1 : Upsample + 3× ResBlock                 → 224×224        │
    │  Level 0 : 3× ResBlock                            → 224×224        │
    └─────────────────────────────────────────────────────────────────────┘
      │
      ▼ GroupNorm → SiLU → Conv3×3 (zeros) → (N, out_channels, 224, 224)

    Paramètres
    ----------
    image_size         : résolution spatiale (224 pour BraTS cropé).
    in_channels        : 5 (4 modalités + 1 seg bruité).
    model_channels     : base channel count (64 pour RTX 4050, 128 pour papier).
    out_channels       : 2 si learn_sigma (pred + log_var), sinon 1.
    num_res_blocks     : ResBlocks par niveau (2 par défaut).
    attention_resolutions : set de facteurs de sous-échantillonnage où
                            l'attention est activée. Ex: {16} avec image=224
                            → attention à la résolution 224//16 = 14×14.
    channel_mult       : tuple de multiplicateurs de canaux par niveau.
                         (1, 2, 4, 4) pour image_size=224 avec 4 niveaux.
    dropout            : taux de dropout dans les ResBlocks.
    conv_resample      : True → convolutions pour up/down (False → pooling).
    dims               : 2 pour 2D (BraTS slices), 3 pour volumes 3D.
    use_checkpoint     : gradient checkpointing sur tous les blocs.
    use_fp16           : dtype du forward (True → float16, False → float32).
    num_heads          : têtes d'attention par AttentionBlock.
    num_head_channels  : si ≥ 0, déduit num_heads = ch // num_head_channels.
    num_heads_upsample : têtes pour les AttentionBlocks du décodeur.
                         -1 → même valeur que num_heads.
    use_scale_shift_norm : active FiLM dans tous les ResBlocks.
    resblock_updown    : True → up/down intégrés dans ResBlock
                         False → modules Upsample/Downsample séparés.
    """

    def __init__(
        self,
        image_size: int,
        in_channels: int,
        model_channels: int,
        out_channels: int,
        num_res_blocks: int,
        attention_resolutions: Sequence[int],
        dropout: float = 0.0,
        channel_mult: tuple[int, ...] = (1, 2, 4, 4),
        conv_resample: bool = True,
        dims: int = 2,
        use_checkpoint: bool = False,
        use_fp16: bool = False,
        num_heads: int = 1,
        num_head_channels: int = -1,
        num_heads_upsample: int = -1,
        use_scale_shift_norm: bool = False,
        resblock_updown: bool = False,
    ) -> None:
        super().__init__()

        # 👈 AJOUTEZ CETTE LIGNE ICI POUR TOUT ÉCRASER
        attention_resolutions = () 
        
        self.image_size            = image_size
        self.in_channels           = in_channels
        self.model_channels        = model_channels
        self.out_channels          = out_channels
        self.num_res_blocks        = num_res_blocks
        self.attention_resolutions = set(attention_resolutions)
        self.dropout               = dropout
        self.channel_mult          = channel_mult
        self.conv_resample         = conv_resample
        self.dims                  = dims
        self.use_checkpoint        = use_checkpoint
        self.dtype = th.float32

        self.num_heads             = num_heads
        self.num_head_channels     = num_head_channels
        self.num_heads_upsample    = num_heads if num_heads_upsample == -1 else num_heads_upsample
        self.use_scale_shift_norm  = use_scale_shift_norm

        # ── Embedding temporel ───────────────────────────────────────────────
        # sinusoïdal(t, model_channels) → MLP → vecteur de dimension 4×model_channels
        # Le facteur ×4 (time_embed_dim) est standard dans DDPM : donne assez
        # de capacité au MLP pour encoder les 1000 niveaux de bruit distincts.
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        # ── Encodeur ─────────────────────────────────────────────────────────
        # Premier bloc : projection de l'entrée vers model_channels
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(
                conv_nd(dims, in_channels, model_channels, 3, padding=1)
            )
        ])
        self._feature_size    = model_channels
        input_block_chans     = [model_channels]   # stack pour les skip connections
        ch = model_channels
        ds = 1  # facteur de sous-échantillonnage courant (1 = résolution pleine)

        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers: list[nn.Module] = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels

                # Attention activée si le facteur de sous-échantillonnage courant
                # est dans attention_resolutions (ex: ds=16 → résolution 14×14 pour 224px)
                if ds in self.attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_checkpoint=use_checkpoint,
                        )
                    )

                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)

            # Downsample entre les niveaux (sauf après le dernier)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch, time_embed_dim, dropout,
                            out_channels=out_ch, dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        # ── Goulot d'étranglement (Bottleneck) ───────────────────────────────
        # ResBlock → AttentionBlock → ResBlock
        # L'attention ici est toujours activée (résolution minimale = plus petite)
        # C'est là que le modèle développe sa représentation globale du bruit.
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch, time_embed_dim, dropout,
                dims=dims, use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_checkpoint=use_checkpoint,
            ),
            ResBlock(
                ch, time_embed_dim, dropout,
                dims=dims, use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        # ── Décodeur ─────────────────────────────────────────────────────────
        # Symétrique de l'encodeur avec skip connections (U-Net classique)
        self.output_blocks = nn.ModuleList([])

        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):  # +1 pour le bloc post-upsample
                # Concatène les canaux du skip correspondant
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,           # ch courant + skip
                        time_embed_dim,
                        dropout,
                        out_channels=model_channels * mult,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = model_channels * mult

                if ds in self.attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            num_heads=self.num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_checkpoint=use_checkpoint,
                        )
                    )

                # Upsample au dernier bloc de chaque niveau (sauf niveau 0)
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch, time_embed_dim, dropout,
                            out_channels=out_ch, dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2  # retour à la résolution supérieure

                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        # ── Couche de sortie ─────────────────────────────────────────────────
        # GroupNorm + SiLU + Conv3×3 (zeros init) → (N, out_channels, H, W)
        # out_channels = 2 si learn_sigma (pred_noise + log_variance)
        #             = 1 sinon (pred_noise seulement)
        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )

    # -----------------------------------------------------------------------
    # Propriétés utilitaires
    # -----------------------------------------------------------------------

    @property
    def n_params(self) -> int:
        """Nombre total de paramètres entraînables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @property
    def n_params_millions(self) -> float:
        return self.n_params / 1e6

    # -----------------------------------------------------------------------
    # Conversion fp16 / fp32 (pour AMP manuel — non utilisé avec torch.cuda.amp)
    # -----------------------------------------------------------------------

    def convert_to_fp16(self) -> None:
        """
        Convertit les couches du tronc (entrée, milieu, sortie) en float16.
        N'affecte PAS le time_embed (reste en fp32 pour la stabilité).
        """
        def _to_fp16(m):
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                m.weight.data = m.weight.data.half()
                if m.bias is not None:
                    m.bias.data = m.bias.data.half()

        self.input_blocks.apply(_to_fp16)
        self.middle_block.apply(_to_fp16)
        self.output_blocks.apply(_to_fp16)

    def convert_to_fp32(self) -> None:
        """Inverse de convert_to_fp16."""
        def _to_fp32(m):
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                m.weight.data = m.weight.data.float()
                if m.bias is not None:
                    m.bias.data = m.bias.data.float()

        self.input_blocks.apply(_to_fp32)
        self.middle_block.apply(_to_fp32)
        self.output_blocks.apply(_to_fp32)

    # -----------------------------------------------------------------------
    # Forward principal
    # -----------------------------------------------------------------------

    def forward(self, x: th.Tensor, timesteps: th.Tensor) -> th.Tensor:
        """
        Forward pass du U-Net de diffusion.

        Paramètres
        ----------
        x         : (N, in_channels, H, W) — entrée 5 canaux (4 IRM + 1 seg bruité).
        timesteps : (N,) — pas de temps entiers (0 à T-1).

        Retourne
        --------
        (N, out_channels, H, W) — prédiction du bruit (ou bruit + log_variance).
        """
        # Vérification de la dimension d'entrée en mode debug
        assert x.shape[1] == self.in_channels, (
            f"Entrée attendue : {self.in_channels} canaux, reçu : {x.shape[1]}"
        )

        # ── 1. Embedding temporel ────────────────────────────────────────────
        # sinusoïdal(t) → (N, model_channels)
        # MLP           → (N, 4*model_channels)
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        # ── 2. Encodeur avec accumulation des skip connections ───────────────
        hs: list[th.Tensor] = []
        h = x # cast vers le dtype du modèle (fp16 ou fp32)

        for module in self.input_blocks:
            h = module(h, emb)
            hs.append(h)     # sauvegarde pour les skip connections du décodeur

        # ── 3. Goulot d'étranglement ─────────────────────────────────────────
        h = self.middle_block(h, emb)

        # ── 4. Décodeur avec skip connections ────────────────────────────────
        for module in self.output_blocks:
            # Concat avec le skip correspondant (LIFO depuis l'encodeur)
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb)

        # Retour en fp32 pour la loss (stabilité numérique)
        h = h.to(x.dtype)

        # ── 5. Projection de sortie ──────────────────────────────────────────
        return self.out(h)

    def __repr__(self) -> str:
        return (
            f"UNetModel("
            f"image_size={self.image_size}, "
            f"in={self.in_channels}→out={self.out_channels}, "
            f"model_channels={self.model_channels}, "
            f"channel_mult={self.channel_mult}, "
            f"num_res_blocks={self.num_res_blocks}, "
            f"attention_resolutions={sorted(self.attention_resolutions)}, "
            f"use_scale_shift_norm={self.use_scale_shift_norm}, "
            f"use_checkpoint={self.use_checkpoint}, "
            f"params={self.n_params_millions:.2f}M"
            f")"
        )


# ===========================================================================
# SECTION 8 — FACTORY : CONSTRUCTION DEPUIS CONFIG
# ===========================================================================

def build_unet_from_config(cfg) -> UNetModel:
    """
    Construit l'UNetModel depuis une instance de Config (config.py).

    Déduit automatiquement :
      - out_channels : 2 si learn_sigma (pred + log_var), 1 sinon
      - channel_mult : depuis image_size si cfg.model.channel_mult est vide
      - attention_resolutions : depuis la chaîne "16" → {image_size // 16}

    Paramètre
    ---------
    cfg : instance de Config (depuis config.py).

    Retourne
    --------
    UNetModel configuré et prêt à être déplacé sur le device.

    Exemple
    -------
    >>> from config import get_config_rtx4050
    >>> from unet import build_unet_from_config
    >>> cfg = get_config_rtx4050()
    >>> model = build_unet_from_config(cfg).to(cfg.hardware.device)
    >>> print(model)
    """
    m = cfg.model
    d = cfg.diffusion

    # ── out_channels ─────────────────────────────────────────────────────────
    # Si le modèle apprend aussi la variance (learn_sigma=True), la sortie
    # est doublée : [pred_noise | log_variance] sur la dimension des canaux.
    out_channels = 2 if d.learn_sigma else 1

    # ── channel_mult ─────────────────────────────────────────────────────────
    if m.channel_mult:
        channel_mult = tuple(int(x) for x in m.channel_mult.split(","))
    else:
        # Valeurs par défaut adaptées à la résolution (identiques à l'original)
        _channel_mult_map = {
            512: (1, 1, 2, 2, 4, 4),
            256: (1, 1, 2, 2, 4, 4),
            224: (1, 2, 4, 4),       # 4 niveaux : 224→112→56→28→14
            128: (1, 1, 2, 3, 4),
            64:  (1, 2, 3, 4),
        }
        if m.image_size not in _channel_mult_map:
            raise ValueError(
                f"image_size={m.image_size} non supporté sans channel_mult explicite. "
                f"Valeurs supportées : {list(_channel_mult_map.keys())}"
            )
        channel_mult = _channel_mult_map[m.image_size]

    # ── attention_resolutions ─────────────────────────────────────────────────
    # La chaîne "16" dans ModelConfig signifie : activer l'attention quand le
    # facteur de sous-échantillonnage ds == image_size // 16.
    #
    # CORRECTION BUG #E :
    # UNetModel compare `ds in self.attention_resolutions` où ds est un facteur
    # de downsample (1, 2, 4, 8…), PAS une résolution en pixels.
    # Avec channel_mult=(1,2,4,4) → 3 downsamples → ds_max = 2^3 = 8.
    # Il faut donc passer les facteurs ds directement, pas image_size//r.
    #
    # Correspondance pour image_size=224, attention_resolutions="16" :
    #   Résolution cible : 224 // 16 = 14 px
    #   Facteur ds requis : image_size // résolution_cible = 224 // 14 = 16
    #   Mais ds_max avec (1,2,4,4) = 8 → on plafonne à ds_max pour ne pas
    #   désactiver l'attention silencieusement.
    #
    # Calcul correct : ds = image_size // (image_size // int(r)) = int(r)
    # Donc "16" → ds=16, mais avec channel_mult=(1,2,4,4) ds_max=8.
    # On prend min(int(r), ds_max) pour garantir qu'au moins le dernier
    # niveau de downsample a l'attention.
    n_downsamples = len(channel_mult) - 1          # nombre de downsamples
    ds_max        = 2 ** n_downsamples              # facteur de sous-échantillonnage maximal

    attention_ds = []
    for r in m.attention_resolutions.split(","):
        r_int = int(r.strip())
        # ds réel correspondant au niveau où la résolution == image_size // r_int
        ds_target = r_int
        # Si ds_target dépasse ds_max, on utilise ds_max (dernier niveau)
        effective_ds = min(ds_target, ds_max)
        if effective_ds not in attention_ds:
            attention_ds.append(effective_ds)

    log.debug(
        "build_unet_from_config : channel_mult=%s → n_downsamples=%d, ds_max=%d, "
        "attention_resolutions='%s' → attention_ds=%s",
        channel_mult, n_downsamples, ds_max, m.attention_resolutions, attention_ds,
    )

    return UNetModel(
        image_size=m.image_size,
        in_channels=m.in_channels,           # 5
        model_channels=m.num_channels,        # 64 (RTX 4050) ou 128 (papier)
        out_channels=out_channels,
        num_res_blocks=m.num_res_blocks,
        attention_resolutions=attention_ds,
        dropout=m.dropout,
        channel_mult=channel_mult,
        conv_resample=True,
        dims=2,
        use_checkpoint=m.use_checkpoint,
        use_fp16=cfg.hardware.mixed_precision,
        num_heads=m.num_heads,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=m.use_scale_shift_norm,
        resblock_updown=m.resblock_updown,
    )


# ===========================================================================
# SECTION 9 — POINT D'ENTRÉE : VALIDATION RAPIDE
# ===========================================================================

if __name__ == "__main__":
    """
    Validation rapide du U-Net : forward pass, VRAM, nombre de paramètres.
    Lance : python unet.py [--image_size 224] [--num_channels 64] [--learn_sigma]
    """
    import sys

    parser = argparse.ArgumentParser(description="Validation UNetModel")
    parser.add_argument("--image_size",     type=int,  default=224)
    parser.add_argument("--num_channels",   type=int,  default=64)
    parser.add_argument("--num_res_blocks", type=int,  default=2)
    parser.add_argument("--num_heads",      type=int,  default=1)
    parser.add_argument("--learn_sigma",    action="store_true", default=True)
    parser.add_argument("--use_checkpoint", action="store_true", default=True)
    parser.add_argument("--use_scale_shift_norm", action="store_true", default=False)
    parser.add_argument("--batch_size",     type=int,  default=1)
    parser.add_argument("--device",         type=str,  default="cuda" if th.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Déduction du channel_mult
    _cm = {224: (1, 2, 4, 4), 256: (1, 1, 2, 2, 4, 4), 128: (1, 1, 2, 3, 4), 64: (1, 2, 3, 4)}
    channel_mult = _cm.get(args.image_size, (1, 2, 4, 4))

    # attention_resolutions : uniquement à ds=16 (résolution basse)
    attention_ds = [args.image_size // 16]

    out_channels = 2 if args.learn_sigma else 1

    print(f"\n{'='*65}")
    print(f"  Validation UNetModel — device : {args.device}")
    print(f"{'='*65}")
    print(f"  image_size         : {args.image_size}×{args.image_size}")
    print(f"  in_channels        : 5 (4 IRM + 1 seg)")
    print(f"  out_channels       : {out_channels} ({'pred + log_var' if args.learn_sigma else 'pred seulement'})")
    print(f"  model_channels     : {args.num_channels}")
    print(f"  channel_mult       : {channel_mult}")
    print(f"  num_res_blocks     : {args.num_res_blocks}")
    print(f"  attention_ds       : {attention_ds} px (≡ résolution {[args.image_size // d for d in attention_ds]}×)")
    print(f"  use_scale_shift    : {args.use_scale_shift_norm}")
    print(f"  gradient_checkpoint: {args.use_checkpoint}")
    print(f"{'='*65}\n")
# Forcer la désactivation de l'attention pour correspondre à l'ancien checkpoint
    attention_ds = ()  # 👈 AJOUTEZ CETTE LIGNE
    model = UNetModel(
        image_size=args.image_size,
        in_channels=5,
        model_channels=args.num_channels,
        out_channels=out_channels,
        num_res_blocks=args.num_res_blocks,
        attention_resolutions=attention_ds,
        channel_mult=channel_mult,
        num_heads=args.num_heads,
        use_checkpoint=args.use_checkpoint,
        use_scale_shift_norm=args.use_scale_shift_norm,
    ).to(args.device)

    print(model)
    print(f"\n  Paramètres totaux : {model.n_params_millions:.2f}M")

    # ── Forward pass test ────────────────────────────────────────────────────
    x_test = th.randn(
        args.batch_size, 5, args.image_size, args.image_size,
        device=args.device
    )
    t_test = th.randint(0, 1000, (args.batch_size,), device=args.device)

    print(f"\n  Forward pass : x={tuple(x_test.shape)}, t={tuple(t_test.shape)}")

    if args.device == "cuda":
        th.cuda.reset_peak_memory_stats()

    with th.no_grad():
        out = model(x_test, t_test)

    print(f"  Sortie shape  : {tuple(out.shape)}")
    assert out.shape == (args.batch_size, out_channels, args.image_size, args.image_size), (
        f"Shape incorrecte : {out.shape}"
    )

    if args.device == "cuda":
        peak_mb = th.cuda.max_memory_allocated() / 1024**2
        print(f"  VRAM pic (inférence, no_grad) : {peak_mb:.1f} MB")
        print(f"  VRAM dispo RTX 4050          : ~6000 MB")
        print(f"  Marge VRAM estimée           : {6000 - peak_mb:.0f} MB")
        print(f"  (entraînement ≈ 3-4× plus de VRAM qu'inférence)")

    print(f"\n✓ Forward pass validé.\n")