"""
Mirror U-Net
This is multimodal fission, not fusion: the two branches are joined only by
(a) shared bottleneck *weights* and (b) the auxiliary bottleneck decoder /
classifier, which are training-time regularizers. The primary segmentation
output is D_P(E_P(x_P)) -- a function of PET alone -- and is returned as plain
(B, 1, H, W) logits so the existing eval/metrics path consumes it unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvBlock2D, TransposeConvBlock2D, AttentionBlock2D

def shuffle_patches(x, patch=16, generator=None):
    """Shuffle non-overlapping patches independently for each input sample.

    Any bottom/right remainder smaller than a full patch is left unchanged.
    """
    b, c, h, w = x.shape
    gh, gw = h // patch, w // patch
    if gh == 0 or gw == 0:
        return x
    ch, cw = gh * patch, gw * patch

    region = x[:, :, :ch, :cw]
    # (B, C, gh, gw, patch, patch) -> flatten the patch grid
    tiles = region.reshape(b, c, gh, patch, gw, patch).permute(0, 1, 2, 4, 3, 5)
    tiles = tiles.reshape(b, c, gh * gw, patch, patch)

    perm = torch.rand(b, gh * gw, device=x.device, generator=generator).argsort(dim=1)
    perm = perm.view(b, 1, gh * gw, 1, 1).expand_as(tiles)
    tiles = torch.gather(tiles, 2, perm)

    tiles = tiles.reshape(b, c, gh, gw, patch, patch).permute(0, 1, 2, 4, 3, 5)
    out = x.clone()
    out[:, :, :ch, :cw] = tiles.reshape(b, c, ch, cw)
    return out


def add_gaussian_noise(x, sigma=0.1, generator=None):
    """The paper's alternative transform G(x_C). Inputs are scaled to [0, 1] by
    the dataloader, so the result is clamped back into range."""
    noise = torch.empty_like(x).normal_(0.0, sigma, generator=generator)
    return torch.clamp(x + noise, 0.0, 1.0)


class _Encoder2D(nn.Module):
    """Downsampling path of `unet.Unet`, without the bottleneck.

    The bottleneck is held by `MirrorUNet` itself because it is the shared
    layer (L = {5}), so both branches must call the *same* module.
    """

    def __init__(self, in_chans, chans, num_pool_layers, drop_prob,
                 use_att=False, use_res=False, leaky_negative_slope=0.0):
        super().__init__()
        self.use_att = use_att
        self.down_sample_layers = nn.ModuleList(
            [ConvBlock2D(in_chans, chans, drop_prob, use_res, leaky_negative_slope)]
        )
        if use_att:
            self.down_att_layers = nn.ModuleList([AttentionBlock2D(chans)])

        ch = chans
        for _ in range(num_pool_layers - 1):
            self.down_sample_layers.append(
                ConvBlock2D(ch, ch * 2, drop_prob, use_res, leaky_negative_slope)
            )
            if use_att:
                self.down_att_layers.append(AttentionBlock2D(ch * 2))
            ch *= 2
        self.out_chans = ch

    def forward(self, x):
        """Returns (pooled features for the bottleneck, skip-connection stack)."""
        stack = []
        out = x
        for idx, layer in enumerate(self.down_sample_layers):
            out = layer(out)
            if self.use_att:
                out = self.down_att_layers[idx](out)
            stack.append(out)
            out = F.avg_pool2d(out, kernel_size=2, stride=2)
        return out, stack


class _Decoder2D(nn.Module):
    """Upsampling path of `unet.Unet` with modality-specific skip connections."""

    def __init__(self, bottleneck_chans, out_chans, num_pool_layers, drop_prob,
                 use_att=False, use_res=False, leaky_negative_slope=0.0):
        super().__init__()
        self.num_pool_layers = num_pool_layers
        self.use_att = use_att

        self.up_transpose_conv = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        if use_att:
            self.up_att = nn.ModuleList()

        ch = bottleneck_chans // 2
        for _ in range(num_pool_layers):
            self.up_transpose_conv.append(
                TransposeConvBlock2D(ch * 2, ch, leaky_negative_slope)
            )
            self.up_conv.append(
                ConvBlock2D(ch * 2, ch, drop_prob, use_res, leaky_negative_slope)
            )
            if use_att:
                self.up_att.append(AttentionBlock2D(ch))
            ch //= 2

        self.out_conv = nn.Conv2d(ch * 2, out_chans, kernel_size=1, stride=1)

    def forward(self, x, stack):
        out = x
        stack = list(stack)
        for idx in range(self.num_pool_layers):
            skip = stack.pop()
            out = self.up_transpose_conv[idx](out)

            # Handle shape mismatch due to odd input dims (as in unet.Unet)
            diff_h = skip.shape[-2] - out.shape[-2]
            diff_w = skip.shape[-1] - out.shape[-1]
            if diff_h != 0 or diff_w != 0:
                out = F.pad(out, [0, diff_w, 0, diff_h], mode="reflect")

            out = torch.cat([out, skip], dim=1)
            out = self.up_conv[idx](out)
            if self.use_att:
                out = self.up_att[idx](out)
        return self.out_conv(out)


class _BottleneckDecoder2D(nn.Module):
    """Auxiliary multimodal decoder D_BTL: no skip connections, by design.
    Takes E_C(x_C) (+) E_P(x_P) channel-concatenated, reduces with a 1x1 conv,
    and upsamples to full resolution to reconstruct PET.
    """

    def __init__(self, bottleneck_chans, out_chans, num_pool_layers, drop_prob,
                 use_res=False, leaky_negative_slope=0.0):
        super().__init__()
        self.fuse = nn.Conv2d(2 * bottleneck_chans, bottleneck_chans,
                              kernel_size=1, bias=False)

        self.up_transpose_conv = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        ch = bottleneck_chans
        for _ in range(num_pool_layers):
            self.up_transpose_conv.append(
                TransposeConvBlock2D(ch, ch // 2, leaky_negative_slope)
            )
            self.up_conv.append(
                ConvBlock2D(ch // 2, ch // 2, drop_prob, use_res, leaky_negative_slope)
            )
            ch //= 2
        self.out_conv = nn.Conv2d(ch, out_chans, kernel_size=1, stride=1)

    def forward(self, shared):
        out = self.fuse(shared)
        for up, conv in zip(self.up_transpose_conv, self.up_conv):
            out = conv(up(out))
        return self.out_conv(out)


class _TumorClassifier(nn.Module):
    """Bottleneck classifier T(.) from (v3): tumor / no tumor from
    E_C(x_C) (+) E_P(x_P)."""

    def __init__(self, bottleneck_chans, drop_prob=0.0, hidden=None):
        super().__init__()
        hidden = hidden or bottleneck_chans // 2
        self.net = nn.Sequential(
            nn.Linear(2 * bottleneck_chans, hidden),
            nn.LeakyReLU(0.0, inplace=True),
            nn.Dropout(drop_prob),
            nn.Linear(hidden, 1),
        )

    def forward(self, shared):
        pooled = F.adaptive_avg_pool2d(shared, 1).flatten(1)
        return self.net(pooled)


# ---------------------------------------------------------------------------
# Mirror U-Net (v3)
# ---------------------------------------------------------------------------
class MirrorUNet(nn.Module):
    """Mirror U-Net (v3) for 2D PET/CT slices.

    Two U-Nets "separated by a horizontal mirror": a CT branch and a PET
    branch, each with its own encoder, decoder and skip connections, joined by
    a *shared bottleneck* (the paper's best sharing scheme, L = {5}) plus an
    auxiliary bottleneck decoder and tumor classifier fed by the concatenated
    bottleneck features of both branches.

    Task assignment (v3):
      - PET branch   -> lesion segmentation  (PRIMARY, the returned logits)
      - CT branch    -> CT reconstruction from Phi(x_C)   (auxiliary, train-only)
      - bottleneck   -> PET reconstruction, no skips      (auxiliary, train-only)
      - bottleneck   -> tumor / no-tumor classification   (auxiliary, train-only)

    The CT -> primary coupling is through *parameters*, not features: the
    bottleneck block is one module called by both branches, so CT
    reconstruction and the two bottleneck tasks shape the weights that the PET
    branch segments through. At inference the primary output depends on PET
    only (see README_mirror_unet.md).

    Args:
        in_chans_ct (int): CT input channels. Default 1.
        in_chans_pet (int): PET input channels. Default 1.
        out_chans (int): Segmentation output channels. Default 1.
        chans (int): Base feature width. Default 32.
        num_pool_layers (int): Down/up sampling stages per branch. Default 4.
        drop_prob (float): Dropout probability. Default 0.2.
        use_att (bool): Attention blocks in the two modality branches. Default False.
        use_res (bool): Residual ConvBlock2D. Default False.
        leaky_negative_slope (float): LeakyReLU slope. Default 0.0.
        self_supervision (str): Phi(.) for the CT branch -- "shuffle" (paper's
            best), "noise", or "none". Default "shuffle".
        shuffle_patch (int): Patch size for "shuffle". Default 16.
        noise_sigma (float): Sigma for "noise". Default 0.1.
        use_bottleneck_decoder (bool): (v2) PET reconstruction head. Default True.
        use_classifier (bool): (v3) tumor classifier head. Default True.
        shared_sees_clean_ct (bool): Feed the untransformed CT to the shared
            heads, as Eqs. 2-3 are written. Default True.
        lambda_seg / lambda_rec / lambda_class (float): Loss weights; see
            `mirror_loss` and the README.

    Example:
        >>> model = MirrorUNet(chans=32, num_pool_layers=4)
        >>> ct, pet = torch.randn(2, 1, 256, 256), torch.randn(2, 1, 256, 256)
        >>> model.eval()(ct, pet).shape
        torch.Size([2, 1, 256, 256])
    """

    def __init__(self,
                 in_chans_ct: int = 1,
                 in_chans_pet: int = 1,
                 out_chans: int = 1,
                 chans: int = 32,
                 num_pool_layers: int = 4,
                 drop_prob: float = 0.2,
                 use_att: bool = False,
                 use_res: bool = False,
                 leaky_negative_slope: float = 0.0,
                 self_supervision: str = "shuffle",
                 shuffle_patch: int = 16,
                 noise_sigma: float = 0.1,
                 use_bottleneck_decoder: bool = True,
                 use_classifier: bool = True,
                 shared_sees_clean_ct: bool = True,
                 lambda_seg: float = 1.0,
                 lambda_rec: float = 2e-4,
                 lambda_class: float = 2e-3,
                 ):
        super().__init__()
        if self_supervision not in ("shuffle", "noise", "none"):
            raise ValueError(
                f"self_supervision must be 'shuffle', 'noise' or 'none', "
                f"got {self_supervision!r}"
            )

        self.num_pool_layers = num_pool_layers
        self.use_att = use_att
        self.self_supervision = self_supervision
        self.shuffle_patch = shuffle_patch
        self.noise_sigma = noise_sigma
        self.use_bottleneck_decoder = use_bottleneck_decoder
        self.use_classifier = use_classifier
        self.shared_sees_clean_ct = shared_sees_clean_ct
        self.lambda_seg = lambda_seg
        self.lambda_rec = lambda_rec
        self.lambda_class = lambda_class

        enc_kwargs = dict(
            chans=chans, num_pool_layers=num_pool_layers, drop_prob=drop_prob,
            use_att=use_att, use_res=use_res,
            leaky_negative_slope=leaky_negative_slope,
        )
        self.enc_ct = _Encoder2D(in_chans_ct, **enc_kwargs)
        self.enc_pet = _Encoder2D(in_chans_pet, **enc_kwargs)

        # ---- the single shared layer, L = {5} -------------------------------
        # One module, called by both branches: this *is* the weight sharing.
        enc_out = self.enc_ct.out_chans
        self.bottleneck_chans = enc_out * 2
        self.bottleneck = ConvBlock2D(
            enc_out, self.bottleneck_chans, drop_prob, use_res, leaky_negative_slope
        )
        self.bottleneck_att = AttentionBlock2D(self.bottleneck_chans) if use_att else None

        dec_kwargs = dict(
            bottleneck_chans=self.bottleneck_chans, num_pool_layers=num_pool_layers,
            drop_prob=drop_prob, use_att=use_att, use_res=use_res,
            leaky_negative_slope=leaky_negative_slope,
        )
        # PET branch -> primary segmentation; CT branch -> reconstruction.
        self.dec_pet = _Decoder2D(out_chans=out_chans, **dec_kwargs)
        self.dec_ct = _Decoder2D(out_chans=in_chans_ct, **dec_kwargs)

        self.dec_btl = _BottleneckDecoder2D(
            bottleneck_chans=self.bottleneck_chans, out_chans=in_chans_pet,
            num_pool_layers=num_pool_layers, drop_prob=drop_prob,
            use_res=use_res, leaky_negative_slope=leaky_negative_slope,
        ) if use_bottleneck_decoder else None

        self.classifier = _TumorClassifier(
            self.bottleneck_chans, drop_prob=drop_prob
        ) if use_classifier else None

        self._aux = None            # outputs of the last training forward
        self.last_loss_terms = {}   # populated by mirror_loss, for logging

    # -- Phi(.) --------------------------------------------------------------
    def transform_ct(self, ct):
        """Apply the configured self-supervision transform to CT input."""
        if self.self_supervision == "shuffle":
            return shuffle_patches(ct, self.shuffle_patch)
        if self.self_supervision == "noise":
            return add_gaussian_noise(ct, self.noise_sigma)
        return ct

    def _encode(self, encoder, x):
        """Encoder + the shared bottleneck."""
        feat, stack = encoder(x)
        btl = self.bottleneck(feat)
        if self.bottleneck_att is not None:
            btl = self.bottleneck_att(btl)
        return btl, stack

    # -- forward -------------------------------------------------------------
    def forward_all(self, ct, pet, apply_phi=None):
        """Run every branch and return all outputs, in any mode.

        Used by the training loss and by the readout script; `forward` wraps it
        so that the primary logits stay a plain tensor for the eval path.
        """
        if apply_phi is None:
            apply_phi = self.training

        # PET branch -- the primary task.
        pet_btl, pet_stack = self._encode(self.enc_pet, pet)
        seg_logits = self.dec_pet(pet_btl, pet_stack)

        # CT branch -- reconstruct the clean CT from the transformed input.
        ct_in = self.transform_ct(ct) if apply_phi else ct
        ct_btl, ct_stack = self._encode(self.enc_ct, ct_in)
        ct_recon = self.dec_ct(ct_btl, ct_stack)

        # Shared representation E_C(x_C) (+) E_P(x_P) for the auxiliary heads.
        # Eqs. 2-3 feed them the untransformed CT, which costs a second CT
        # encoder pass; set shared_sees_clean_ct=False to reuse Phi(x_C).
        if self.shared_sees_clean_ct and apply_phi and self.self_supervision != "none":
            ct_btl_shared, _ = self._encode(self.enc_ct, ct)
        else:
            ct_btl_shared = ct_btl

        out = {
            "seg_logits": seg_logits,
            "ct_recon": ct_recon,
            "ct_target": ct,
            "ct_input": ct_in,
            "pet_target": pet,
            "pet_recon": None,
            "tumor_logits": None,
        }

        if self.dec_btl is not None or self.classifier is not None:
            shared = torch.cat([ct_btl_shared, pet_btl], dim=1)
            if self.dec_btl is not None:
                out["pet_recon"] = self.dec_btl(shared)
            if self.classifier is not None:
                out["tumor_logits"] = self.classifier(shared)
        return out

    def forward(self, ct, pet):
        """Args: ct, pet -- each (B, C, H, W). Same order as `trainer._forward`.

        Returns plain (B, out_chans, H, W) segmentation logits in eval mode, and
        `(logits, aux_dict)` while training, so `out[0]` is the primary head
        either way.
        """
        self._aux = None
        out = self.forward_all(ct, pet)
        if not self.training:
            return out["seg_logits"]
        self._aux = out
        return out["seg_logits"], out

    # -- loss ----------------------------------------------------------------
    def mirror_loss(self, seg_loss, target):
        """
        Args:
            seg_loss (Tensor): scalar L_DiceCE(y, D_P(E_P(x_P))) from the
                trainer's existing criterion, on the primary logits.
            target (Tensor): (B, 1, H, W) ground-truth mask; the tumor-presence
                label c is derived from it per slice.

        Returns:
            Tensor: scalar total loss.
        """
        aux = self._aux
        if aux is None:
            raise RuntimeError(
                "mirror_loss() needs a preceding training forward; got none "
                "(model in eval mode, or mirror_loss called twice)."
            )

        terms = {"loss_seg": seg_loss.detach()}
        total = self.lambda_seg * seg_loss

        # ||x_C - D_C(E_C(Phi(x_C)))||_2 and ||x_P - D_BTL(...)||_2, as MSE.
        rec = F.mse_loss(aux["ct_recon"], aux["ct_target"].float())
        terms["loss_rec_ct"] = rec.detach()
        if aux["pet_recon"] is not None:
            rec_pet = F.mse_loss(aux["pet_recon"], aux["pet_target"].float())
            terms["loss_rec_pet"] = rec_pet.detach()
            rec = rec + rec_pet
        total = total + self.lambda_rec * rec

        if aux["tumor_logits"] is not None:
            # c in {0, 1}: does this slice contain any lesion voxel?
            c = (target.flatten(1).sum(dim=1) > 0).float().unsqueeze(1)
            cls = F.binary_cross_entropy_with_logits(aux["tumor_logits"], c)
            terms["loss_class"] = cls.detach()
            total = total + self.lambda_class * cls

        terms["loss_total"] = total.detach()
        self.last_loss_terms = {k: v.item() for k, v in terms.items()}
        self._aux = None
        return total
