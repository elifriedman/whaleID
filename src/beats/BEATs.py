# --------------------------------------------------------
# BEATs: Audio Pre-Training with Acoustic Tokenizers (https://arxiv.org/abs/2212.09058)
# Github source: https://github.com/microsoft/unilm/tree/master/beats
# Copyright (c) 2022 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Based on fairseq code bases
# https://github.com/pytorch/fairseq
# --------------------------------------------------------


import math

import torch
import torch.nn as nn
from torch.nn import LayerNorm
import torch.nn.functional as F
import torchaudio.compliance.kaldi as ta_kaldi
import torchaudio.functional as taF

from .backbone import (
    TransformerEncoder,
)

import logging
from typing import Optional

logger = logging.getLogger(__name__)


ALL_AUGMENTATIONS = ("time_shift", "mixup", "spec_augment", "pitch_shift")


def _time_shift(source: torch.Tensor, max_shift_samples: int = 3200) -> torch.Tensor:
    """Random time shift per sample in [-max_shift_samples, +max_shift_samples] with zero padding.

    At 16 kHz, 3200 samples = 200 ms.
    """
    B, T = source.shape
    shifts = torch.randint(-max_shift_samples, max_shift_samples + 1, (B,))
    out = torch.zeros_like(source)
    for i in range(B):
        s = int(shifts[i].item())
        if s > 0:
            out[i, s:] = source[i, : T - s]
        elif s < 0:
            out[i, : T + s] = source[i, -s:]
        else:
            out[i] = source[i]
    return out


def _pitch_shift(source: torch.Tensor, sample_rate: int = 16000, max_pct: float = 0.10) -> torch.Tensor:
    """Random pitch shift per sample by up to ±max_pct (10%) in frequency.

    10% frequency change = 12 * log2(1.10) ≈ 1.65 semitones.
    """
    max_steps = 12.0 * math.log2(1.0 + max_pct)
    B, T = source.shape
    out = torch.empty_like(source)
    for i in range(B):
        n_steps = float(torch.empty(1).uniform_(-max_steps, max_steps).item())
        shifted = taF.pitch_shift(source[i : i + 1], sample_rate, n_steps).squeeze(0)
        if shifted.shape[-1] < T:
            shifted = F.pad(shifted, (0, T - shifted.shape[-1]))
        elif shifted.shape[-1] > T:
            shifted = shifted[..., :T]
        out[i] = shifted
    return out


def _mixup(
    source: torch.Tensor,
    noise: torch.Tensor,
    min_snr_db: float = -5.0,
    max_snr_db: float = 10.0,
) -> torch.Tensor:
    """Mix source with noise at a random SNR in [min_snr_db, max_snr_db] dB per sample.

    Samples whose corresponding noise row is all-zero are returned unchanged
    (caller can mask out samples that should not be mixed).
    """
    B = source.shape[0]
    snr_db = torch.empty(B, device=source.device).uniform_(min_snr_db, max_snr_db)
    src_power = (source ** 2).mean(dim=1) + 1e-10
    noise_power = (noise ** 2).mean(dim=1) + 1e-10
    snr_linear = 10.0 ** (snr_db / 10.0)
    scale = torch.sqrt(src_power / (noise_power * snr_linear))
    has_noise = (noise.abs().sum(dim=1) > 0).to(scale.dtype)
    scale = scale * has_noise
    return source + noise * scale.unsqueeze(-1)


def _spec_augment(
    fbank: torch.Tensor,
    max_freq_mask: int = 20,
    max_time_mask: int = 40,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """SpecAugment frequency and time masking on fbank of shape [B, T, F_mel]."""
    B, T, F_mel = fbank.shape
    for i in range(B):
        for _ in range(num_freq_masks):
            f = int(torch.randint(0, max_freq_mask + 1, (1,)).item())
            if f > 0 and F_mel - f > 0:
                f0 = int(torch.randint(0, F_mel - f, (1,)).item())
                fbank[i, :, f0 : f0 + f] = 0
        for _ in range(num_time_masks):
            t = int(torch.randint(0, max_time_mask + 1, (1,)).item())
            if t > 0 and T - t > 0:
                t0 = int(torch.randint(0, T - t, (1,)).item())
                fbank[i, t0 : t0 + t, :] = 0
    return fbank


class BEATsConfig:
    def __init__(self, cfg=None):
        self.input_patch_size: int = -1  # path size of patch embedding
        self.embed_dim: int = 512  # patch embedding dimension
        self.conv_bias: bool = False  # include bias in conv encoder

        self.encoder_layers: int = 12  # num encoder layers in the transformer
        self.encoder_embed_dim: int = 768  # encoder embedding dimension
        self.encoder_ffn_embed_dim: int = 3072  # encoder embedding dimension for FFN
        self.encoder_attention_heads: int = 12  # num encoder attention heads
        self.activation_fn: str = "gelu"  # activation function to use

        self.layer_wise_gradient_decay_ratio: float = 1.0  # ratio for layer-wise gradient decay
        self.layer_norm_first: bool = False  # apply layernorm first in the transformer
        self.deep_norm: bool = False  # apply deep_norm first in the transformer

        # dropouts
        self.dropout: float = 0.1  # dropout probability for the transformer
        self.attention_dropout: float = 0.1  # dropout probability for attention weights
        self.activation_dropout: float = 0.0  # dropout probability after activation in FFN
        self.encoder_layerdrop: float = 0.0  # probability of dropping a tarnsformer layer
        self.dropout_input: float = 0.0  # dropout to apply to the input (after feat extr)

        # positional embeddings
        self.conv_pos: int = 128  # number of filters for convolutional positional embeddings
        self.conv_pos_groups: int = 16  # number of groups for convolutional positional embedding

        # relative position embedding
        self.relative_position_embedding: bool = False  # apply relative position embedding
        self.num_buckets: int = 320  # number of buckets for relative position embedding
        self.max_distance: int = 1280  # maximum distance for relative position embedding
        self.gru_rel_pos: bool = False  # apply gated relative position embedding

        # label predictor
        self.finetuned_model: bool = False  # whether the model is a fine-tuned model.
        self.predictor_dropout: float = 0.1  # dropout probability for the predictor
        self.predictor_class: int = 527  # target class number for the predictor

        if cfg is not None:
            self.update(cfg)

    def update(self, cfg: dict):
        self.__dict__.update(cfg)


class BEATs(nn.Module):
    def __init__(
            self,
            cfg: BEATsConfig,
    ) -> None:
        super().__init__()
        logger.info(f"BEATs Config: {cfg.__dict__}")

        self.cfg = cfg

        self.embed = cfg.embed_dim
        self.post_extract_proj = (
            nn.Linear(self.embed, cfg.encoder_embed_dim)
            if self.embed != cfg.encoder_embed_dim
            else None
        )

        self.input_patch_size = cfg.input_patch_size
        self.patch_embedding = nn.Conv2d(1, self.embed, kernel_size=self.input_patch_size, stride=self.input_patch_size,
                                         bias=cfg.conv_bias)

        self.dropout_input = nn.Dropout(cfg.dropout_input)

        assert not cfg.deep_norm or not cfg.layer_norm_first
        self.encoder = TransformerEncoder(cfg)
        self.layer_norm = LayerNorm(self.embed)

        if cfg.finetuned_model:
            self.predictor_dropout = nn.Dropout(cfg.predictor_dropout)
            self.predictor = nn.Linear(cfg.encoder_embed_dim, cfg.predictor_class)
        else:
            self.predictor = None

    def forward_padding_mask(
            self,
            features: torch.Tensor,
            padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        extra = padding_mask.size(1) % features.size(1)
        if extra > 0:
            padding_mask = padding_mask[:, :-extra]
        padding_mask = padding_mask.view(
            padding_mask.size(0), features.size(1), -1
        )
        padding_mask = padding_mask.all(-1)
        return padding_mask

    def preprocess(
            self,
            source: torch.Tensor,
            fbank_mean: float = 15.41663,
            fbank_std: float = 6.55582,
            augmentations: Optional[list] = None,
            mixup_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute fbank features, optionally applying augmentations.

        Args:
            augmentations: list with any of "time_shift", "mixup",
                "spec_augment", "pitch_shift". None or [] disables all.
            mixup_noise: [B, T] background to mix into source for the "mixup"
                augmentation. Rows that are all-zero are skipped.
        """
        augs = augmentations or []

        if "time_shift" in augs:
            source = _time_shift(source)
        if "pitch_shift" in augs:
            source = _pitch_shift(source, sample_rate=16000)
        if "mixup" in augs and mixup_noise is not None:
            source = _mixup(source, mixup_noise)

        fbanks = []
        for waveform in source:
            waveform = waveform.unsqueeze(0) * 2 ** 15
            fbank = ta_kaldi.fbank(waveform, num_mel_bins=128, sample_frequency=16000, frame_length=25, frame_shift=10)
            fbanks.append(fbank)
        fbank = torch.stack(fbanks, dim=0)
        fbank = (fbank - fbank_mean) / (2 * fbank_std)

        if "spec_augment" in augs:
            fbank = _spec_augment(fbank)

        return fbank

    def extract_features(
            self,
            source: torch.Tensor,
            padding_mask: Optional[torch.Tensor] = None,
            fbank_mean: float = 15.41663,
            fbank_std: float = 6.55582,
            augmentations: Optional[list] = None,
            mixup_noise: Optional[torch.Tensor] = None,
    ):
        fbank = self.preprocess(
            source,
            fbank_mean=fbank_mean,
            fbank_std=fbank_std,
            augmentations=augmentations,
            mixup_noise=mixup_noise,
        )

        if padding_mask is not None:
            padding_mask = self.forward_padding_mask(fbank, padding_mask)

        fbank = fbank.unsqueeze(1)
        features = self.patch_embedding(fbank)
        features = features.reshape(features.shape[0], features.shape[1], -1)
        features = features.transpose(1, 2)
        features = self.layer_norm(features)

        if padding_mask is not None:
            padding_mask = self.forward_padding_mask(features, padding_mask)

        if self.post_extract_proj is not None:
            features = self.post_extract_proj(features)

        x = self.dropout_input(features)

        x, layer_results = self.encoder(
            x,
            padding_mask=padding_mask,
        )

        if self.predictor is not None:
            x = self.predictor_dropout(x)
            logits = self.predictor(x)

            if padding_mask is not None and padding_mask.any():
                logits[padding_mask] = 0
                logits = logits.sum(dim=1)
                logits = logits / (~padding_mask).sum(dim=1).unsqueeze(-1).expand_as(logits)
            else:
                logits = logits.mean(dim=1)

            lprobs = torch.sigmoid(logits)

            return lprobs, padding_mask
        else:
            return x, padding_mask
