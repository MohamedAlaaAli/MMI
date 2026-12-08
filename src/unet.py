"""CNN and ViT U-Net architectures for single- and dual-modality segmentation.

The models operate on 2D NCHW image batches. Fusion variants accept CT and PET
as separate tensors; single-stream models accept one tensor whose channel
dimension may contain one modality or concatenated modalities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .blocks import AttentionBlock2D, ConvBlock2D, TransposeConvBlock2D
from .vit_encoder import build_vit_encoder, vit_forward_tapped, build_bridge, vit_llrd_param_groups


class BaseFusionUNet(nn.Module):
    """
    Base class for fusion-based UNets.
    
    Provides common functionality for encoder/decoder building,
    fusion operations, and multi-stream encoding.
    """

    def __init__(self):
        """Initialize shared architecture settings used by fusion subclasses."""
        super().__init__()
        self.fusion_mode = None
        self.use_att = None
        self.use_res = None
        self.num_pool_layers = None

    def _build_encoder(self, in_chans, enc_chans, drop_prob, leaky_slope):
        """Return (ModuleList of ConvBlocks, ModuleList of AttBlocks or None)."""
        layers = nn.ModuleList()
        att_layers = nn.ModuleList() if self.use_att else None

        in_c = in_chans
        for out_c in enc_chans:
            layers.append(
                ConvBlock2D(in_c, out_c, drop_prob, self.use_res, leaky_slope)
            )
            if self.use_att:
                att_layers.append(AttentionBlock2D(out_c))
            in_c = out_c

        return layers, att_layers

    def _build_fuser(self, single_stream_chans: int, mode: str) -> nn.Module:
        """
        Returns a fusion module that takes two tensors of shape (B, C, H, W)
        and produces one tensor of shape (B, C, H, W).
        """
        C = single_stream_chans

        if mode == "concat":
            return nn.Sequential(
                nn.Conv2d(C * 2, C, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(C),
                nn.ReLU(inplace=True),
                nn.Conv2d(C, C, kernel_size=1),
            )

        elif mode in ("add", "avg"):
            return nn.Identity()

        elif mode == "attention":
            # Squeeze-and-Excitation gating
            return _SEFuser(C)

        else:
            raise ValueError(
                f"Unknown fusion_mode '{mode}'. "
                "Choose from ['concat', 'add', 'avg', 'attention']."
            )

    def _fuse(self, fuser: nn.Module, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Apply fusion operator to two same-shape tensors."""
        if self.fusion_mode == "concat":
            return fuser(torch.cat([a, b], dim=1))
        elif self.fusion_mode == "add":
            return a + b
        elif self.fusion_mode == "avg":
            return (a + b) * 0.5
        elif self.fusion_mode == "attention":
            return fuser(a, b)
        raise ValueError(self.fusion_mode)

    def _encode_path(self, x, down_layers, att_layers):
        """Run one encoder path; returns (final_x, skip_stack)."""
        skips = []
        for idx, layer in enumerate(down_layers):
            x = layer(x)
            if self.use_att and att_layers is not None:
                x = att_layers[idx](x)
            skips.append(x)
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        return x, skips

    def _build_decoder(self, bottleneck_chans, enc_chans, drop_prob, leaky_negative_slope):
        """Build decoder layers (transpose conv + conv)."""
        up_transpose_conv = nn.ModuleList()
        up_conv = nn.ModuleList()
        up_att = nn.ModuleList() if self.use_att else None

        ch = bottleneck_chans
        for c in reversed(enc_chans):
            up_transpose_conv.append(
                TransposeConvBlock2D(ch, c, leaky_negative_slope)
            )
            up_conv.append(
                ConvBlock2D(c * 2, c, drop_prob, self.use_res, leaky_negative_slope)
            )
            if self.use_att:
                up_att.append(AttentionBlock2D(c))
            ch = c

        return up_transpose_conv, up_conv, up_att


class IntermediateFusionUNet(BaseFusionUNet):
    """
    Intermediate fusion UNet for CT + PET inputs.

    Architecture:
        - Two independent encoders (CT path, PET path)
        - Fusion at the bottleneck (after the last encoder stage)
        - Single shared decoder with fused skip connections (optional)
        - Single output head

    Fusion strategies:
        - "concat"   : cat(ct, pet) along channel dim, reduce with conv
        - "add"      : element-wise sum
        - "avg"      : element-wise average
        - "attention": learned channel-wise gating (SE-style)

    Args:
        in_chans_ct  (int)  : Input channels for CT.  Default 1.
        in_chans_pet (int)  : Input channels for PET. Default 1.
        out_chans    (int)  : Output channels.        Default 1.
        chans        (int)  : Base feature channels.  Default 32.
        num_pool_layers (int): Encoder/decoder depth. Default 4.
        drop_prob    (float): Dropout probability.    Default 0.2.
        use_att      (bool) : Self-attention in conv blocks. Default False.
        use_res      (bool) : Residual connections.   Default False.
        leaky_negative_slope (float): LeakyReLU slope. Default 0.0.
        fusion_mode  (str)  : One of concat/add/avg/attention. Default "concat".
        fuse_skips   (bool) : Also fuse encoder skips before decoder. Default True.
    """

    def __init__(
        self,
        in_chans_ct: int = 1,
        in_chans_pet: int = 1,
        out_chans: int = 1,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.2,
        use_att: bool = False,
        use_res: bool = False,
        leaky_negative_slope: float = 0.0,
        fusion_mode: str = "concat",
        fuse_skips: bool = True,
    ):
        super().__init__()

        self.num_pool_layers = num_pool_layers
        self.fusion_mode = fusion_mode.lower()
        self.fuse_skips = fuse_skips
        self.use_att = use_att
        self.use_res = use_res

        enc_chans = [chans * (2 ** i) for i in range(num_pool_layers)]
        bottleneck_chans = enc_chans[-1] * 2 

        # CT encoder
        self.ct_down, self.ct_att = self._build_encoder(
            in_chans_ct, enc_chans, drop_prob, leaky_negative_slope
        )
        self.ct_bottleneck = ConvBlock2D(
            enc_chans[-1], bottleneck_chans, drop_prob, use_res, leaky_negative_slope
        )

        # PET encoder
        self.pet_down, self.pet_att = self._build_encoder(
            in_chans_pet, enc_chans, drop_prob, leaky_negative_slope
        )
        self.pet_bottleneck = ConvBlock2D(
            enc_chans[-1], bottleneck_chans, drop_prob, use_res, leaky_negative_slope
        )

        # bottleneck fusion
        self.bottleneck_fuser = self._build_fuser(bottleneck_chans, fusion_mode)

        # per-skip fusion (one per encoder level, from deepest to shallowest)
        if fuse_skips:
            self.skip_fusers = nn.ModuleList([
                self._build_fuser(c, fusion_mode) for c in reversed(enc_chans)
            ])

        # Decoder
        self.up_transpose_conv = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        if use_att:
            self.up_att = nn.ModuleList()

        ch = bottleneck_chans
        for c in reversed(enc_chans):
            self.up_transpose_conv.append(
                TransposeConvBlock2D(ch, c, leaky_negative_slope)
            )
            self.up_conv.append(
                ConvBlock2D(c * 2, c, drop_prob, use_res, leaky_negative_slope)
            )
            if use_att:
                self.up_att.append(AttentionBlock2D(c))
            ch = c

        self.out_conv = nn.Conv2d(ch, out_chans, kernel_size=1)


    def forward(self, ct: torch.Tensor, pet: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            ct  : (B, in_chans_ct,  H, W)
            pet : (B, in_chans_pet, H, W)  — if None, ct is reused (ablation).

        Returns:
            (B, out_chans, H, W)
        """
        if pet is None:
            pet = ct

        ct_pre_bn,  ct_skips  = self._encode_path(ct,  self.ct_down,  self.ct_att)
        pet_pre_bn, pet_skips = self._encode_path(pet, self.pet_down, self.pet_att)

        ct_bn  = self.ct_bottleneck(ct_pre_bn)
        pet_bn = self.pet_bottleneck(pet_pre_bn)

        x = self._fuse(self.bottleneck_fuser, ct_bn, pet_bn)

        if self.fuse_skips:
            fused_skips = [
                self._fuse(fuser, ct_s, pet_s)
                for fuser, ct_s, pet_s
                in zip(self.skip_fusers, reversed(ct_skips), reversed(pet_skips))
            ]
        else:
            fused_skips = list(reversed(ct_skips))

        # Decode
        for idx in range(self.num_pool_layers):
            skip = fused_skips[idx]
            x = self.up_transpose_conv[idx](x)

            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            if dh or dw:
                x = F.pad(x, [0, dw, 0, dh], mode="reflect")

            x = torch.cat([x, skip], dim=1)
            x = self.up_conv[idx](x)
            if self.use_att:
                x = self.up_att[idx](x)

        return self.out_conv(x)


class ViTUNet(BaseFusionUNet):
    """
    ViT encoder + existing conv decoder, for single-stream use, early fusion
    (via in_chans=2), and as the per-modality submodel for late fusion.

    Architecture:
        - Conv stem on raw pixels supplies the finest-resolution skip (a patchified
          ViT has no sub-patch detail).
        - Pretrained timm ViT supplies the remaining (num_pool_layers - 1) skips
          plus the bottleneck, tapped at `tap_indices` and bridged (1x1 channel
          projection at the native 16x16 grid, then chained 2x upsampling) to the
          same (channel, resolution) pairs the CNN `Unet` encoder would produce.
        - Decoder is the same TransposeConvBlock2D/ConvBlock2D/AttentionBlock2D
          stack used elsewhere in this file (built via `_build_decoder`).

    Args:
        in_chans     (int)  : Input channels (2 for early-fusion CT+PET concat). Default 1.
        out_chans    (int)  : Output channels.        Default 1.
        chans        (int)  : Base feature channels.  Default 32.
        num_pool_layers (int): Decoder depth; must equal len(tap_indices). Default 4.
        drop_prob    (float): Dropout probability for the stem/decoder convs. Default 0.2.
        use_att      (bool) : Attention blocks in the decoder. Default False.
        use_res      (bool) : Residual connections in the stem/decoder convs. Default False.
        leaky_negative_slope (float): LeakyReLU slope. Default 0.0.
        vit_name     (str)  : timm model name. Default "vit_base_patch16_224.augreg_in21k".
        img_size     (int)  : Input resolution passed to timm (pos_embed is interpolated). Default 256.
        freeze_blocks(int)  : Number of leading ViT blocks frozen. Default 8.
        tap_indices  (list) : ViT block indices tapped for skips/bottleneck, shallow->deep.
                              Default [2, 5, 8, 11].
        drop_path_rate (float): Stochastic depth rate on trainable blocks. Default 0.1.
        return_feats (bool) : Also return the bottleneck features. Default False.
    """

    def __init__(
        self,
        in_chans: int = 1,
        out_chans: int = 1,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.2,
        use_att: bool = False,
        use_res: bool = False,
        leaky_negative_slope: float = 0.0,
        vit_name: str = "vit_base_patch16_224.augreg_in21k",
        img_size: int = 256,
        freeze_blocks: int = 8,
        tap_indices: list = None,
        drop_path_rate: float = 0.1,
        return_feats: bool = False,
    ):
        super().__init__()

        tap_indices = [2, 5, 8, 11] if tap_indices is None else list(tap_indices)
        if len(tap_indices) != num_pool_layers:
            raise ValueError(
                f"len(tap_indices)={len(tap_indices)} must equal num_pool_layers={num_pool_layers}"
            )

        self.num_pool_layers = num_pool_layers
        self.use_att = use_att
        self.use_res = use_res
        self.tap_indices = tap_indices
        self.freeze_blocks = freeze_blocks
        self.return_feats = return_feats

        enc_chans = [chans * (2 ** i) for i in range(num_pool_layers)]
        bottleneck_chans = enc_chans[-1] * 2

        self.stem = ConvBlock2D(in_chans, chans, drop_prob, use_res, leaky_negative_slope)

        self.vit = build_vit_encoder(vit_name, img_size, in_chans, freeze_blocks, drop_path_rate)
        embed_dim = self.vit.embed_dim

        # tap_indices[0] (shallowest) -> enc_chans[1] skip, ..., last tap -> bottleneck
        target_chans = enc_chans[1:] + [bottleneck_chans]
        self.bridges = nn.ModuleList([
            build_bridge(embed_dim, c, num_pool_layers - 1 - i, leaky_negative_slope)
            for i, c in enumerate(target_chans)
        ])

        self.up_transpose_conv, self.up_conv, self.up_att = self._build_decoder(
            bottleneck_chans, enc_chans, drop_prob, leaky_negative_slope
        )
        self.out_conv = nn.Conv2d(enc_chans[0], out_chans, kernel_size=1)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x : (B, in_chans, H, W)

        Returns:
            (B, out_chans, H, W), or (out, feat) if return_feats=True where feat
            is the bottleneck representation.
        """
        stem_skip = self.stem(x)

        tapped = vit_forward_tapped(self.vit, x, self.tap_indices)
        bridged = [bridge(t) for bridge, t in zip(self.bridges, tapped)]

        bottleneck = bridged[-1]
        skips = [stem_skip] + bridged[:-1]  # shallow -> deep, len == num_pool_layers
        if self.return_feats:
            feat = bottleneck

        decoder_skips = list(reversed(skips))  # deep -> shallow, matches up_* ordering
        out = bottleneck
        for idx in range(self.num_pool_layers):
            skip = decoder_skips[idx]
            out = self.up_transpose_conv[idx](out)

            dh = skip.shape[-2] - out.shape[-2]
            dw = skip.shape[-1] - out.shape[-1]
            if dh or dw:
                out = F.pad(out, [0, dw, 0, dh], mode="reflect")

            out = torch.cat([out, skip], dim=1)
            out = self.up_conv[idx](out)
            if self.use_att:
                out = self.up_att[idx](out)

        out = self.out_conv(out)
        return (out, feat) if self.return_feats else out

    def get_param_groups(
        self,
        vit_lr: float = 1e-5,
        decoder_lr: float = 1e-4,
        llrd_decay: float = 0.75,
        weight_decay: float = 0.05,
    ) -> list:
        """AdamW param groups: LLRD over the ViT, flat `decoder_lr` for everything else."""
        groups = vit_llrd_param_groups(self.vit, self.freeze_blocks, vit_lr, llrd_decay, weight_decay)

        decoder_named = [(n, p) for n, p in self.named_parameters() if not n.startswith("vit.")]
        decay = [p for n, p in decoder_named if p.requires_grad and p.ndim > 1]
        no_decay = [p for n, p in decoder_named if p.requires_grad and p.ndim <= 1]
        if decay:
            groups.append({"params": decay, "lr": decoder_lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": decoder_lr, "weight_decay": 0.0})
        return groups


class IntermediateFusionViTUNet(BaseFusionUNet):
    """
    Intermediate fusion variant of ViTUNet for CT + PET inputs.

    Two independent (conv stem + ViT + bridge) encoders, one per modality, fused
    at each of the `num_pool_layers` skip levels and the bottleneck using the same
    `_build_fuser`/`_fuse` utilities `IntermediateFusionUNet` uses, then a single
    shared decoder (built via `_build_decoder`).

    Fusion strategies: see `BaseFusionUNet._build_fuser` (concat/add/avg/attention).

    Args mirror `IntermediateFusionUNet` plus the ViT-specific knobs from `ViTUNet`.
    """

    def __init__(
        self,
        in_chans_ct: int = 1,
        in_chans_pet: int = 1,
        out_chans: int = 1,
        chans: int = 32,
        num_pool_layers: int = 4,
        drop_prob: float = 0.2,
        use_att: bool = False,
        use_res: bool = False,
        leaky_negative_slope: float = 0.0,
        fusion_mode: str = "concat",
        vit_name: str = "vit_base_patch16_224.augreg_in21k",
        img_size: int = 256,
        freeze_blocks: int = 8,
        tap_indices: list = None,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()

        tap_indices = [2, 5, 8, 11] if tap_indices is None else list(tap_indices)
        if len(tap_indices) != num_pool_layers:
            raise ValueError(
                f"len(tap_indices)={len(tap_indices)} must equal num_pool_layers={num_pool_layers}"
            )

        self.num_pool_layers = num_pool_layers
        self.fusion_mode = fusion_mode.lower()
        self.use_att = use_att
        self.use_res = use_res
        self.tap_indices = tap_indices
        self.freeze_blocks = freeze_blocks

        enc_chans = [chans * (2 ** i) for i in range(num_pool_layers)]
        bottleneck_chans = enc_chans[-1] * 2

        self.ct_stem = ConvBlock2D(in_chans_ct, chans, drop_prob, use_res, leaky_negative_slope)
        self.pet_stem = ConvBlock2D(in_chans_pet, chans, drop_prob, use_res, leaky_negative_slope)

        self.ct_vit = build_vit_encoder(vit_name, img_size, in_chans_ct, freeze_blocks, drop_path_rate)
        self.pet_vit = build_vit_encoder(vit_name, img_size, in_chans_pet, freeze_blocks, drop_path_rate)
        embed_dim = self.ct_vit.embed_dim

        target_chans = enc_chans[1:] + [bottleneck_chans]
        self.ct_bridges = nn.ModuleList([
            build_bridge(embed_dim, c, num_pool_layers - 1 - i, leaky_negative_slope)
            for i, c in enumerate(target_chans)
        ])
        self.pet_bridges = nn.ModuleList([
            build_bridge(embed_dim, c, num_pool_layers - 1 - i, leaky_negative_slope)
            for i, c in enumerate(target_chans)
        ])

        self.bottleneck_fuser = self._build_fuser(bottleneck_chans, fusion_mode)
        self.skip_fusers = nn.ModuleList([
            self._build_fuser(c, fusion_mode) for c in reversed(enc_chans)
        ])

        self.up_transpose_conv, self.up_conv, self.up_att = self._build_decoder(
            bottleneck_chans, enc_chans, drop_prob, leaky_negative_slope
        )
        self.out_conv = nn.Conv2d(enc_chans[0], out_chans, kernel_size=1)

    def forward(self, ct: torch.Tensor, pet: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            ct  : (B, in_chans_ct,  H, W)
            pet : (B, in_chans_pet, H, W) — if None, ct is reused.

        Returns:
            (B, out_chans, H, W)
        """
        if pet is None:
            pet = ct

        ct_stem_skip = self.ct_stem(ct)
        pet_stem_skip = self.pet_stem(pet)

        ct_tapped = vit_forward_tapped(self.ct_vit, ct, self.tap_indices)
        pet_tapped = vit_forward_tapped(self.pet_vit, pet, self.tap_indices)

        ct_bridged = [bridge(t) for bridge, t in zip(self.ct_bridges, ct_tapped)]
        pet_bridged = [bridge(t) for bridge, t in zip(self.pet_bridges, pet_tapped)]

        ct_bn, pet_bn = ct_bridged[-1], pet_bridged[-1]
        ct_skips = [ct_stem_skip] + ct_bridged[:-1]
        pet_skips = [pet_stem_skip] + pet_bridged[:-1]

        x = self._fuse(self.bottleneck_fuser, ct_bn, pet_bn)

        fused_skips = [
            self._fuse(fuser, ct_s, pet_s)
            for fuser, ct_s, pet_s
            in zip(self.skip_fusers, reversed(ct_skips), reversed(pet_skips))
        ]

        for idx in range(self.num_pool_layers):
            skip = fused_skips[idx]
            x = self.up_transpose_conv[idx](x)

            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            if dh or dw:
                x = F.pad(x, [0, dw, 0, dh], mode="reflect")

            x = torch.cat([x, skip], dim=1)
            x = self.up_conv[idx](x)
            if self.use_att:
                x = self.up_att[idx](x)

        return self.out_conv(x)

    def get_param_groups(
        self,
        vit_lr: float = 1e-5,
        decoder_lr: float = 1e-4,
        llrd_decay: float = 0.75,
        weight_decay: float = 0.05,
    ) -> list:
        """AdamW param groups: LLRD over each ViT, flat `decoder_lr` for everything else."""
        groups = vit_llrd_param_groups(self.ct_vit, self.freeze_blocks, vit_lr, llrd_decay, weight_decay)
        groups += vit_llrd_param_groups(self.pet_vit, self.freeze_blocks, vit_lr, llrd_decay, weight_decay)

        decoder_named = [
            (n, p) for n, p in self.named_parameters()
            if not n.startswith("ct_vit.") and not n.startswith("pet_vit.")
        ]
        decay = [p for n, p in decoder_named if p.requires_grad and p.ndim > 1]
        no_decay = [p for n, p in decoder_named if p.requires_grad and p.ndim <= 1]
        if decay:
            groups.append({"params": decay, "lr": decoder_lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": decoder_lr, "weight_decay": 0.0})
        return groups


class _SEFuser(nn.Module):
    """
    Squeeze-and-Excitation fusion gate.

    Concatenates two streams, globally pools, projects to per-channel
    weights, then applies them back to a weighted sum of the two streams.
    """

    def __init__(self, channels: int, reduction: int = 4):
        """Create channel gates for two streams with ``channels`` each."""
        super().__init__()
        mid = max(channels // reduction, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),           
            nn.Flatten(),                      
            nn.Linear(channels * 2, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels * 2),
            nn.Sigmoid(),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Return the channel-gated sum of two equal-shaped feature tensors."""
        combined = torch.cat([a, b], dim=1)
        weights  = self.gate(combined).unsqueeze(-1).unsqueeze(-1)
        wa, wb   = weights.chunk(2, dim=1)
        return wa * a + wb * b

class EarlyIntermediateFusionUNet(BaseFusionUNet):
    """
    Early Intermediate Fusion UNet for CT + PET inputs.

    Architecture:
        - Two independent encoders (CT path, PET path) for first N-K layers
        - Fusion at layer N-K (K layers before bottleneck)
        - Single shared encoder for remaining K layers
        - Shared decoder with fused skip connections
        - Single output head

    Fusion strategies:
        - "concat"   : cat(ct, pet) along channel dim, reduce with conv
        - "add"      : element-wise sum
        - "avg"      : element-wise average
        - "attention": learned channel-wise gating (SE-style)

    Args:
        in_chans_ct  (int)  : Input channels for CT.  Default 1.
        in_chans_pet (int)  : Input channels for PET. Default 1.
        out_chans    (int)  : Output channels.        Default 1.
        chans        (int)  : Base feature channels.  Default 32.
        num_pool_layers (int): Encoder/decoder depth. Default 4.
        fusion_depth (int)  : Number of layers before bottleneck to fuse. Default 2.
        drop_prob    (float): Dropout probability.    Default 0.2.
        use_att      (bool) : Self-attention in conv blocks. Default False.
        use_res      (bool) : Residual connections.   Default False.
        leaky_negative_slope (float): LeakyReLU slope. Default 0.0.
        fusion_mode  (str)  : One of concat/add/avg/attention. Default "concat".
        fuse_skips   (bool) : Also fuse encoder skips before decoder. Default True.
    """

    def __init__(
        self,
        in_chans_ct: int = 1,
        in_chans_pet: int = 1,
        out_chans: int = 1,
        chans: int = 32,
        num_pool_layers: int = 4,
        fusion_depth: int = 2,
        drop_prob: float = 0.2,
        use_att: bool = False,
        use_res: bool = False,
        leaky_negative_slope: float = 0.0,
        fusion_mode: str = "concat",
        fuse_skips: bool = True,
    ):
        super().__init__()

        self.num_pool_layers = num_pool_layers
        self.fusion_depth = min(fusion_depth, num_pool_layers - 1)  # Clamp to valid range
        self.independent_depth = num_pool_layers - self.fusion_depth
        self.fusion_mode = fusion_mode.lower()
        self.fuse_skips = fuse_skips
        self.use_att = use_att
        self.use_res = use_res

        enc_chans = [chans * (2 ** i) for i in range(num_pool_layers)]
        fusion_chans = enc_chans[self.independent_depth - 1] if self.independent_depth > 0 else chans
        bottleneck_chans = enc_chans[-1] * 2

        # CT/PET encoders
        if self.independent_depth > 0:
            self.ct_down_early, self.ct_att_early = self._build_encoder(
                in_chans_ct, enc_chans[:self.independent_depth], drop_prob, leaky_negative_slope
            )
            self.pet_down_early, self.pet_att_early = self._build_encoder(
                in_chans_pet, enc_chans[:self.independent_depth], drop_prob, leaky_negative_slope
            )
        else:
            self.ct_down_early = None
            self.ct_att_early = None
            self.pet_down_early = None
            self.pet_att_early = None

        self.early_fuser = self._build_fuser(fusion_chans, fusion_mode)

        if self.fusion_depth > 0:
            shared_enc_chans = enc_chans[self.independent_depth:num_pool_layers]
            self.shared_down, self.shared_att = self._build_encoder(
                fusion_chans, shared_enc_chans, drop_prob, leaky_negative_slope
            )
        else:
            self.shared_down = None
            self.shared_att = None

        self.bottleneck = ConvBlock2D(
            enc_chans[-1], bottleneck_chans, drop_prob, use_res, leaky_negative_slope
        )

        if fuse_skips:
            self.skip_fusers = nn.ModuleList([
                self._build_fuser(c, fusion_mode) for c in reversed(enc_chans)
            ])

        # Decoder
        self.up_transpose_conv = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        if use_att:
            self.up_att = nn.ModuleList()

        ch = bottleneck_chans
        for c in reversed(enc_chans):
            self.up_transpose_conv.append(
                TransposeConvBlock2D(ch, c, leaky_negative_slope)
            )
            self.up_conv.append(
                ConvBlock2D(c * 2, c, drop_prob, use_res, leaky_negative_slope)
            )
            if use_att:
                self.up_att.append(AttentionBlock2D(c))
            ch = c

        self.out_conv = nn.Conv2d(ch, out_chans, kernel_size=1)

    def forward(self, ct: torch.Tensor, pet: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            ct  : (B, in_chans_ct,  H, W)
            pet : (B, in_chans_pet, H, W) — if None, ct is reused.

        Returns:
            (B, out_chans, H, W)
        """
        if pet is None:
            pet = ct

        all_skips_ct = []
        all_skips_pet = []

        if self.independent_depth > 0:
            ct_early, ct_early_skips = self._encode_path(
                ct, self.ct_down_early, self.ct_att_early
            )
            pet_early, pet_early_skips = self._encode_path(
                pet, self.pet_down_early, self.pet_att_early
            )
            all_skips_ct.extend(ct_early_skips)
            all_skips_pet.extend(pet_early_skips)
        else:
            ct_early, pet_early = ct, pet

        fused = self._fuse(self.early_fuser, ct_early, pet_early)

        if self.fusion_depth > 0:
            shared, shared_skips = self._encode_path(
                fused, self.shared_down, self.shared_att
            )
            all_skips_ct.extend(shared_skips)
            all_skips_pet.extend(shared_skips)
        else:
            shared = fused

        x = self.bottleneck(shared)

        if self.fuse_skips and len(all_skips_ct) > 0:
            fused_skips = [
                self._fuse(fuser, ct_s, pet_s)
                for fuser, ct_s, pet_s
                in zip(self.skip_fusers, reversed(all_skips_ct), reversed(all_skips_pet))
            ]
        else:
            fused_skips = list(reversed(all_skips_ct))

        # Decoder
        for idx in range(self.num_pool_layers):
            skip = fused_skips[idx]
            x = self.up_transpose_conv[idx](x)

            dh = skip.shape[-2] - x.shape[-2]
            dw = skip.shape[-1] - x.shape[-1]
            if dh or dw:
                x = F.pad(x, [0, dw, 0, dh], mode="reflect")

            x = torch.cat([x, skip], dim=1)
            x = self.up_conv[idx](x)
            if self.use_att:
                x = self.up_att[idx](x)

        return self.out_conv(x)


class LateFusionUNet(nn.Module):
    """Fuse the output maps from two UNet-style models.

    Both models must return equal-shaped ``(B, C, H, W)`` tensors. ``concat``
    learns a projection after channel concatenation; ``add`` sums the outputs;
    ``avg`` averages them.

    Args:
        unet1: First model.
        unet2: Second model.
        out_channels: Number of channels expected from each model.
        fusion_mode: One of ``concat``, ``add``, or ``avg``.
        return_feats: Whether to request and include both models' features.
    """

    def __init__(
        self,
        unet1: nn.Module,
        unet2: nn.Module,
        out_channels: int,
        fusion_mode: str = "concat",
        return_feats: bool = False
    ):
        super().__init__()

        self.unet1 = unet1
        self.unet2 = unet2
        self.fusion_mode = fusion_mode.lower()
        self.return_feats = return_feats
        

        if self.fusion_mode == "concat":
            self.fusion = nn.Sequential(
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=1),
            )

        elif self.fusion_mode in ["add", "avg"]:
            self.fusion = nn.Identity()

        else:
            raise ValueError(
                f"Unsupported fusion mode: {fusion_mode}. "
                f"Choose from ['concat', 'add', 'avg']"
            )

    def forward(self, x1, x2=None):
        """Fuse predictions for ``x1`` and ``x2`` (defaults to ``x1``).

        Returns the fused output and either the feature pair or a duplicate of
        the fused output when ``return_feats`` is false, preserving this
        wrapper's existing tuple interface.
        """

        if x2 is None:
            x2 = x1

        if self.return_feats:
            out1, feat1 = self.unet1(x1)
            out2, feat2 = self.unet2(x2)            
        else:
            out1 = self.unet1(x1)
            out2 = self.unet2(x2)

        if self.fusion_mode == "concat":
            fused = torch.cat([out1, out2], dim=1)
            fused = self.fusion(fused)

        elif self.fusion_mode == "add":
            fused = out1 + out2

        elif self.fusion_mode == "avg":
            fused = (out1 + out2) / 2

        return fused, (feat1, feat2) if self.return_feats else fused

class Unet(nn.Module):
    """
    2D U-Net with optional attention, residual connections, and bottleneck features.

    The encoder-decoder uses 2D convolutions and skip connections. Inputs and
    logits use NCHW layout; this class does not implement multi-head outputs.

    Args:
        in_chans (int): Number of input channels. Default 1.
        out_chans (int): Number of output channels. Default 1.
        chans (int): Base number of feature channels. Default 32.
        num_pool_layers (int): Number of down/up sampling layers. Default 4.
        drop_prob (float): Dropout probability. Default 0.2.
        use_att (bool): Whether to include attention blocks. Default False.
        use_res (bool): Whether to use residual connections. Default False.
        leaky_negative_slope (float): Negative slope for LeakyReLU. Default 0.0.
        return_feats (bool): Also return the bottleneck feature tensor.

    Example:
        >>> model = Unet(in_chans=2, out_chans=1)
        >>> x = torch.randn(1, 2, 256, 256)
        >>> model(x).shape
        torch.Size([1, 1, 256, 256])
    """
    def __init__(self,
                in_chans:int = 1,
                out_chans:int = 1,
                chans:int = 32,
                num_pool_layers:int = 4,
                drop_prob:float = 0.2,
                use_att:bool = False,
                use_res = False,
                leaky_negative_slope:float = 0.0,
                return_feats:bool = False
                ):

        super().__init__()
        self.in_chans = in_chans
        self.out_chans = out_chans
        self.chans = chans
        self.num_pool_layers = num_pool_layers
        self.drop_prob = drop_prob
        self.use_res = use_res
        self.use_att = use_att
        self.leaky_negative_slope = leaky_negative_slope
        self.return_feats = return_feats

        self.down_sample_layers = nn.ModuleList(
            [
                ConvBlock2D(
                    in_chans = in_chans,
                    out_chans = chans,
                    drop_prob = drop_prob, 
                    use_res = self.use_res, 
                    leaky_negative_slope = leaky_negative_slope
                    )
            ]
        )


        if use_att:
            self.down_att_layers = nn.ModuleList([AttentionBlock2D(chans)])

        ch = chans
        for i in range(num_pool_layers - 1):
            self.down_sample_layers.append(ConvBlock2D(ch, ch * 2, drop_prob, self.use_res, leaky_negative_slope))
            if use_att:
                self.down_att_layers.append(AttentionBlock2D(ch * 2))
            ch *= 2
        
        self.conv = ConvBlock2D(ch, ch * 2, drop_prob, self.use_res, leaky_negative_slope)
        if use_att:
            self.conv_att = AttentionBlock2D(ch * 2)

        self.up_conv = nn.ModuleList()
        self.up_transpose_conv = nn.ModuleList()

        if use_att:
            self.up_att = nn.ModuleList()

        for _ in range(num_pool_layers):
            self.up_transpose_conv.append(TransposeConvBlock2D(ch * 2, ch, leaky_negative_slope))
            self.up_conv.append(ConvBlock2D(ch * 2, ch, drop_prob, self.use_res, leaky_negative_slope))
            if use_att:
                self.up_att.append(AttentionBlock2D(ch))
            ch //= 2

        self.out_conv = nn.Conv2d(ch * 2, self.out_chans, kernel_size=1, stride=1)


    def forward(self, image: torch.Tensor):
        """Compute logits for an NCHW image batch.

        Args:
            image: Input tensor with shape ``(B, in_chans, H, W)``.

        Returns:
            Logits with shape ``(B, out_chans, H, W)``. If ``return_feats`` is
            enabled, returns ``(logits, bottleneck_features)``.
        """
        stack = []
        output = image

        # Downsampling path
        for idx, layer in enumerate(self.down_sample_layers):
            output = layer(output)
            if self.use_att:
                output = self.down_att_layers[idx](output)
            stack.append(output)
            output = F.avg_pool2d(output, kernel_size=2, stride=2)

        # Bottleneck
        output = self.conv(output)
        if self.use_att:
            output = self.conv_att(output)
        
        if self.return_feats:
            feat =  output

        # Upsampling path
        for idx in range(self.num_pool_layers):
            skip_connection = stack.pop()
            output = self.up_transpose_conv[idx](output)

            # Handle shape mismatch due to odd input dims
            diff_h = skip_connection.shape[-2] - output.shape[-2]
            diff_w = skip_connection.shape[-1] - output.shape[-1]
            if diff_h != 0 or diff_w != 0:
                output = F.pad(output, [0, diff_w, 0, diff_h], mode="reflect")

            # Concatenate with skip connection
            output = torch.cat([output, skip_connection], dim=1)
            output = self.up_conv[idx](output)

            if self.use_att:
                output = self.up_att[idx](output)

        logits = self.out_conv(output)
        return (logits, feat) if self.return_feats else logits