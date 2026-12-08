"""Pretrained ViT setup, feature taps, and decoder utilities for U-Net models."""

import timm
import torch.nn as nn

from .blocks import TransposeConvBlock2D


def build_vit_encoder(
    name: str = "vit_base_patch16_224.augreg_in21k",
    img_size: int = 256,
    in_chans: int = 1,
    freeze_blocks: int = 8,
    drop_path_rate: float = 0.1,
) -> nn.Module:
    """
    Build a pretrained timm ViT encoder adapted to `in_chans`/`img_size`, with
    `blocks[:freeze_blocks]` frozen and everything else (patch_embed, pos_embed,
    cls_token, the remaining blocks, and the final norm) trainable.

    timm handles pos_embed interpolation (224 -> img_size) and patch-embed conv
    channel adaptation (3 -> in_chans) internally when pretrained=True.
    """
    vit = timm.create_model(
        name,
        pretrained=True,
        img_size=img_size,
        in_chans=in_chans,
        num_classes=0,
    )

    depth = len(vit.blocks)
    if not (0 <= freeze_blocks <= depth):
        raise ValueError(f"freeze_blocks={freeze_blocks} out of range for depth={depth}")

    for block in vit.blocks[:freeze_blocks]:
        block.requires_grad_(False)
        block.drop_path1.drop_prob = 0.0
        block.drop_path2.drop_prob = 0.0

    for block in vit.blocks[freeze_blocks:]:
        block.drop_path1.drop_prob = drop_path_rate
        block.drop_path2.drop_prob = drop_path_rate

    return vit


def vit_forward_tapped(vit: nn.Module, x, tap_indices):
    """
    Run `vit` on `x` and return the hidden states at `tap_indices`, reshaped to
    (B, embed_dim, H/patch_size, W/patch_size) with prefix/cls tokens stripped,
    ordered shallow -> deep to match `tap_indices`.
    """
    return vit.forward_intermediates(
        x,
        indices=tap_indices,
        norm=True,
        output_fmt="NCHW",
        intermediates_only=True,
    )


def _is_no_decay(name: str, param) -> bool:
    """Identify ViT parameters conventionally excluded from weight decay."""
    if param.ndim <= 1:
        return True
    return any(key in name for key in ("pos_embed", "cls_token", "reg_token"))


def vit_llrd_param_groups(
    vit: nn.Module,
    freeze_blocks: int,
    vit_lr: float,
    llrd_decay: float,
    weight_decay: float,
) -> list:
    """
    AdamW param groups (decay/no-decay split) for a ViT built by `build_vit_encoder`,
    with layer-wise LR decay across the trainable blocks.

    Tiers (shallow -> deep): patch_embed/pos_embed/cls_token = tier 0, each
    trainable block one tier higher, final `norm` shares the deepest (peak) tier
    with the last block. Frozen blocks (`blocks[:freeze_blocks]`) are skipped
    entirely since they have `requires_grad=False`.
    """
    depth = len(vit.blocks)
    num_trainable = depth - freeze_blocks

    def lr_for_tier(tier: int) -> float:
        return vit_lr * (llrd_decay ** (num_trainable - tier))

    groups = []

    def add(named_params, tier: int):
        decay = [p for n, p in named_params if p.requires_grad and not _is_no_decay(n, p)]
        no_decay = [p for n, p in named_params if p.requires_grad and _is_no_decay(n, p)]
        lr = lr_for_tier(tier)
        if decay:
            groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})

    stem_named = [
        (n, p) for n, p in vit.named_parameters()
        if not n.startswith("blocks.") and not n.startswith("norm.")
    ]
    add(stem_named, tier=0)

    for i, block in enumerate(vit.blocks[freeze_blocks:], start=freeze_blocks):
        named = [(f"blocks.{i}.{n}", p) for n, p in block.named_parameters()]
        add(named, tier=i - freeze_blocks + 1)

    norm_named = [(f"norm.{n}", p) for n, p in vit.norm.named_parameters()]
    add(norm_named, tier=num_trainable)

    return groups


def build_bridge(
    embed_dim: int,
    target_chans: int,
    num_upsamples: int,
    leaky_negative_slope: float = 0.0,
) -> nn.Module:
    """
    Project a (B, embed_dim, H, W) ViT feature grid down to `target_chans` at the
    same resolution, then upsample `num_upsamples` times (each 2x) at that lower
    channel width. Channel projection happens before upsampling to keep
    intermediate activations small.
    """
    layers = [nn.Conv2d(embed_dim, target_chans, kernel_size=1)]
    for _ in range(num_upsamples):
        layers.append(
            TransposeConvBlock2D(target_chans, target_chans, leaky_negative_slope)
        )
    return nn.Sequential(*layers)
