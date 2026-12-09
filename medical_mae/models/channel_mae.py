"""
MAE with ChannelViT tokenisation (Bao et al., "Channel Vision Transformers: An Image Is Worth 1 x 16 x 16 Words",
arXiv:2309.16108, https://github.com/insitro/ChannelViT).

Instead of one token per spatial patch that mixes all channels, every channel (here: every group of
`channel_group_size` adjacent spectral bands) is patchified on its own:

    token(c, n) = W x[c, p_n] + pos_n + chn_c

- W, the patch projection, is shared by all channel groups.
- pos_n (fixed 2D sin-cos, as in the MAE) is shared by all channel groups, so the model can tell that two tokens
  show the same location.
- chn_c is a learnable embedding per channel group.
- The CLS token gets neither.

The sequence has G * N tokens (G channel groups, N spatial patches), in channel-major order.

Hierarchical Channel Sampling (HCS, paper Sec. 3.2) is used during training if `hcs` is set: draw m uniformly from
{1, ..., G}, then a uniformly random subset of m channel groups. Only those groups are given to the encoder; there is
no rescaling, as fewer channels only shorten the sequence. The subset is drawn once per batch. The decoder still
reconstructs all G groups, so the dropped groups count as masked and are part of the loss.

The paper has no masked-autoencoder variant. The masking here is an adaptation:
- mask_mode "spatial" masks a location in all channel groups at once. With smooth spectra this stops the task from
  turning into interpolation between neighbouring bands, and the returned mask is exact per patch, which the
  evaluation and the reconstruction plots need.
- mask_mode "token" masks every (channel group, location) token independently, like the original MAE does
  over its sequence.

`forward` returns pred and mask in the layout of `MAESTER`: pred (N, L, p*p*C) as given by `patchify`, and mask
(N, L). In "token" mode the mask is the fraction of masked channel groups per location. `infer_latent` returns
(N, 1 + L, D): the CLS token, then the mean over the channel groups of the token features at each location.
"""

import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed

from medical_mae.models.mae import MAESTER


class ChannelMAESTER(MAESTER):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=1,
        channel_group_size=1,
        hcs=True,
        mask_mode="spatial",
        **kwargs,
    ):
        assert in_chans % channel_group_size == 0, "in_chans must be divisible by channel_group_size"
        assert mask_mode in ("spatial", "token"), f"unknown mask_mode {mask_mode!r}"
        super().__init__(img_size=img_size, patch_size=patch_size, in_chans=in_chans, **kwargs)

        self.channel_group_size = channel_group_size
        self.num_groups = in_chans // channel_group_size
        self.hcs = hcs
        self.mask_mode = mask_mode
        embed_dim = self.embed_dim
        decoder_embed_dim = self.mask_token.shape[-1]

        # one projection shared by all channel groups
        self.patch_embed = PatchEmbed(img_size, patch_size, channel_group_size, embed_dim)
        self.channel_embed = nn.Parameter(torch.zeros(1, self.num_groups, 1, embed_dim))
        self.decoder_channel_embed = nn.Parameter(torch.zeros(1, self.num_groups, 1, decoder_embed_dim))
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * channel_group_size, bias=True)

        self.initialize_weights()

    def initialize_weights(self):
        super().initialize_weights()
        if hasattr(self, "channel_embed"):
            torch.nn.init.normal_(self.channel_embed, std=0.02)
            torch.nn.init.normal_(self.decoder_channel_embed, std=0.02)

    # ------------------------------------------------------------------------------------------------
    # layout helpers

    def _group_tokens(self, imgs):
        """(B, C, H, W) -> (B, G, N, p*p*k): the pixels of every (channel group, patch) token."""
        p, k, G = self.patch_embed.patch_size[0], self.channel_group_size, self.num_groups
        B, _, H, W = imgs.shape
        h, w = H // p, W // p
        x = imgs.reshape(B, G, k, h, p, w, p)
        x = torch.einsum("bgkhpwq->bghwpqk", x)
        return x.reshape(B, G, h * w, p * p * k)

    def _to_patchified(self, tokens):
        """(B, G, N, p*p*k) -> (B, N, p*p*C), the layout of `patchify` (channel index = g * k + j)."""
        p, k, G = self.patch_embed.patch_size[0], self.channel_group_size, self.num_groups
        B, _, N, _ = tokens.shape
        x = tokens.reshape(B, G, N, p, p, k)
        x = torch.einsum("bgnpqk->bnpqgk", x)
        return x.reshape(B, N, p * p * G * k)

    def _sample_groups(self, device):
        """Channel groups given to the encoder: all of them, or an HCS sample while training."""
        G = self.num_groups
        if not (self.training and self.hcs):
            return torch.arange(G, device=device)
        m = int(torch.randint(1, G + 1, ()))
        return torch.randperm(G, device=device)[:m].sort().values

    # ------------------------------------------------------------------------------------------------

    def forward_encoder(self, imgs, mask_ratio):
        """
        Returns the encoded tokens (B, 1 + V, D) with the CLS token first, the mask (B, G, N) with 1 = not seen by
        the encoder, and vis_idx (B, V): the index in [0, G * N) of every visible token in the full sequence.
        """
        B, _, H, W = imgs.shape
        G, k = self.num_groups, self.channel_group_size
        groups = self._sample_groups(imgs.device)
        Gs = len(groups)

        # embed every selected channel group with the shared projection
        x = imgs.reshape(B, G, k, H, W)[:, groups]
        x = self.patch_embed(x.reshape(B * Gs, k, H, W))  # (B * Gs, N, D)
        N, D = x.shape[1], x.shape[2]
        x = x.reshape(B, Gs, N, D)
        x = x + self.pos_embed[:, None, 1:, :] * self.pos_encode_w + self.channel_embed[:, groups]

        len_keep = int(N * (1 - mask_ratio))
        if self.mask_mode == "spatial":
            ids_keep = torch.rand(B, N, device=x.device).argsort(dim=1)[:, :len_keep]  # (B, K)
            x = torch.gather(x, 2, ids_keep[:, None, :, None].expand(-1, Gs, -1, D)).reshape(B, Gs * len_keep, D)
            vis_idx = (groups[None, :, None] * N + ids_keep[:, None, :]).reshape(B, -1)
        else:
            keep = int(Gs * N * (1 - mask_ratio))
            ids_keep = torch.rand(B, Gs * N, device=x.device).argsort(dim=1)[:, :keep]
            x = torch.gather(x.reshape(B, Gs * N, D), 1, ids_keep[..., None].expand(-1, -1, D))
            vis_idx = groups[ids_keep // N] * N + ids_keep % N

        mask = torch.ones(B, G * N, device=x.device)
        mask.scatter_(1, vis_idx, 0.0)

        cls_tokens = (self.cls_token + self.pos_embed[:, :1, :]).expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask.reshape(B, G, N), vis_idx

    def forward_decoder(self, x, vis_idx):
        """(B, 1 + V, D) encoder output -> (B, G, N, p*p*k) reconstruction of every token."""
        x = self.decoder_embed(x)
        B, _, Dd = x.shape
        G = self.num_groups
        N = self.patch_embed.num_patches

        full = self.mask_token.expand(B, G * N, Dd).to(x.dtype).clone()
        full.scatter_(1, vis_idx[..., None].expand(-1, -1, Dd), x[:, 1:])
        full = full.reshape(B, G, N, Dd) + self.decoder_pos_embed[:, None, 1:, :] + self.decoder_channel_embed
        cls = x[:, :1] + self.decoder_pos_embed[:, :1, :]
        x = torch.cat([cls, full.reshape(B, G * N, Dd)], dim=1)

        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)[:, 1:, :]
        return x.reshape(B, G, N, -1)

    def forward_loss(self, imgs, pred, mask):
        """pred: (B, G, N, p*p*k); mask: (B, G, N), 1 = masked."""
        target = self._group_tokens(imgs)
        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.0e-6) ** 0.5
        loss = ((pred - target) ** 2).mean(dim=-1)
        return (loss * mask).sum() / mask.sum()

    def forward(self, imgs, mask_ratio=0.75):
        latent, mask, vis_idx = self.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, vis_idx)
        loss = self.forward_loss(imgs, pred, mask)
        return loss, self._to_patchified(pred), mask.mean(dim=1)

    def _infer(self, x):
        """(B, C, H, W) -> (B, 1 + N, D): CLS token, then the mean over the channel groups per location."""
        latent, mask, vis_idx = self.forward_encoder(x, 0.0)
        B, _, D = latent.shape
        G, N = self.num_groups, self.patch_embed.num_patches
        tokens = torch.zeros(B, G * N, D, device=latent.device, dtype=latent.dtype)
        tokens.scatter_(1, vis_idx[..., None].expand(-1, -1, D), latent[:, 1:])
        return torch.cat([latent[:, :1], tokens.reshape(B, G, N, D).mean(dim=1)], dim=1)
