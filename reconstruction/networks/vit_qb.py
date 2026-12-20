"""v34: a Vision-Transformer autoencoder with a QB layer, for the architecture-independence experiment
(revision, Reviewer 3 comment 4).

No convolution and no skip connection: the image is cut into p x p patches, a Transformer encoder maps the
tokens, every token is projected to q values that pass through one QB layer (N = tokens x q elements; 256 x 128
= 32,768 at 128^2 with p = 8, as in the U-Net), and a Transformer decoder maps the QB outputs back to patches.
Everything the decoder sees has passed through the QB layer, so the bound I(X; X_hat) <= N c(eps) holds as for
the U-Net. The output dictionary is the one of UNet_QB, so the QBAE worker, losses and evaluation are unchanged.
"""
import torch
from torch import nn

from networks.base_units.quasibinarize import QuasiBinarizingLayer


class Block(nn.Module):
    """Pre-norm Transformer block."""

    def __init__(self, dim, heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ViT_QB(nn.Module):
    def __init__(self, in_channels=1, image_size=128, patch=8, dim=384, enc_depth=6, dec_depth=6, heads=6,
                 qb_per_token=128, epsilon=10.0, using_heaviside=False, adding_noise_in_test=False,
                 bottleneck_type="qb", fsq_levels=4):
        super().__init__()
        assert image_size % patch == 0
        self.c, self.p, self.g = in_channels, patch, image_size // patch
        self.tokens = self.g * self.g
        self.q = qb_per_token
        pd = in_channels * patch * patch
        self.embed = nn.Linear(pd, dim)
        self.pos_enc = nn.Parameter(torch.zeros(1, self.tokens, dim))
        self.pos_dec = nn.Parameter(torch.zeros(1, self.tokens, dim))
        nn.init.trunc_normal_(self.pos_enc, std=0.02)
        nn.init.trunc_normal_(self.pos_dec, std=0.02)
        self.encoder = nn.Sequential(*[Block(dim, heads) for _ in range(enc_depth)])
        self.enc_norm = nn.LayerNorm(dim)
        self.to_qb = nn.Linear(dim, qb_per_token)
        self.bottleneck = QuasiBinarizingLayer(self.tokens * qb_per_token, epsilon_per_dimension=epsilon,
                                               using_heaviside=using_heaviside,
                                               adding_noise_in_test=adding_noise_in_test,
                                               bottleneck_type=bottleneck_type, fsq_levels=fsq_levels)
        self.from_qb = nn.Linear(qb_per_token, dim)
        self.decoder = nn.Sequential(*[Block(dim, heads) for _ in range(dec_depth)])
        self.dec_norm = nn.LayerNorm(dim)
        self.to_pix = nn.Linear(dim, pd)
        self.to_logvar = nn.Linear(dim, pd)
        self._using_heaviside = using_heaviside
        self._adding_noise_in_test = adding_noise_in_test
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # same switches as UNet_QB (set by the QBAE worker for the different test-time readouts)
    @property
    def using_heaviside(self):
        return self._using_heaviside

    @using_heaviside.setter
    def using_heaviside(self, value):
        assert isinstance(value, bool)
        self._using_heaviside = value
        self.bottleneck.using_heaviside = value

    @property
    def adding_noise_in_test(self):
        return self._adding_noise_in_test

    @adding_noise_in_test.setter
    def adding_noise_in_test(self, value):
        assert isinstance(value, bool)
        self._adding_noise_in_test = value
        self.bottleneck.adding_noise_in_test = value

    def patchify(self, x):
        b = x.shape[0]
        x = x.reshape(b, self.c, self.g, self.p, self.g, self.p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(b, self.tokens, self.c * self.p * self.p)

    def unpatchify(self, t):
        b = t.shape[0]
        t = t.reshape(b, self.g, self.g, self.c, self.p, self.p).permute(0, 3, 1, 4, 2, 5)
        return t.reshape(b, self.c, self.g * self.p, self.g * self.p)

    def forward(self, x, shortcut_multiplier=1.0):
        # shortcut_multiplier: scales the U-Net skips in UNet_QB; accepted for the same call signature, unused here
        b = x.shape[0]
        h = self.embed(self.patchify(x)) + self.pos_enc
        h = self.enc_norm(self.encoder(h))
        res = self.bottleneck(self.to_qb(h).reshape(b, self.tokens * self.q))
        z = res["x"]
        d = self.from_qb(z.reshape(b, self.tokens, self.q)) + self.pos_dec
        d = self.dec_norm(self.decoder(d))
        unnoised_z = res["unnoised_x"]
        return {
            "x_hat": self.unpatchify(self.to_pix(d)),
            "log_var": self.unpatchify(self.to_logvar(d)) / 100.0,
            "firing_rate": torch.mean(z, dim=1),
            "real_firing_rate": torch.where(unnoised_z > 0.5, 1.0, 0.0).mean(dim=1),
            "unnoised_z": unnoised_z,
            "z": z,
            "top_recon_loss": torch.zeros((b, 1, 1, 1), device=x.device, dtype=x.dtype),
        }
