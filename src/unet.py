import torch
import torch.nn as nn

from modules import SinusoidalPosEmb, ResNetBlock, SelfAttention2D


class UNet(nn.Module):
    """Predict RGB noise from a 128x128 image, timestep, and optional RGB color."""

    def __init__(self):
        super().__init__()

        emb_dim = 256
        channels = (64, 128, 256, 512)

        # Map timestamp and rgb to learned embeddings (with the same size)
        self.time_embedding = nn.Sequential(
            SinusoidalPosEmb(emb_dim),
            nn.Linear(emb_dim, emb_dim * 4),
            nn.SiLU(),
            nn.Linear(emb_dim * 4, emb_dim),
        )
        self.color_embedding = nn.Sequential(
            nn.Linear(3, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

        # Classifyer free guidance
        self.null_color_emb = nn.Parameter(torch.randn(1, emb_dim))

        self.input_conv = nn.Conv2d(3, channels[0], kernel_size=3, padding=1)
        self.encoder_blocks = nn.ModuleList(
            [nn.ModuleList([ResNetBlock(ch, ch, emb_dim),
                            ResNetBlock(ch, ch, emb_dim)]) for ch in channels]
        )
        self.downsamples = nn.ModuleList(
            [nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
             for in_ch, out_ch in zip(channels, channels[1:])]
            + [nn.Conv2d(channels[-1], channels[-1], kernel_size=3,
                         stride=2, padding=1)]
        )
        self.encoder_attention = SelfAttention2D(512)

        self.middle_block1 = ResNetBlock(512, 512, emb_dim)
        self.middle_attention = SelfAttention2D(512)
        self.middle_block2 = ResNetBlock(512, 512, emb_dim)

        decoder_channels = tuple(reversed(channels))
        self.upsamples = nn.ModuleList(
            [nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            ) for in_ch, out_ch in zip((512,) + decoder_channels[:-1],
                                       decoder_channels)]
        )
        self.decoder_blocks = nn.ModuleList(
            [nn.ModuleList([ResNetBlock(ch * 2, ch, emb_dim),
                            ResNetBlock(ch, ch, emb_dim)])
             for ch in decoder_channels]
        )
        self.decoder_attention = SelfAttention2D(512)
        
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, channels[0]),
            nn.SiLU(),
            nn.Conv2d(channels[0], 3, kernel_size=3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: [B, 3, 128, 128]
        t: [B]
        c: [B, 3] or None
        drop_mask: [B] boolean-tensor (True = drop color during training)
        """
        B = x.shape[0]
        t_emb = self.time_embedding(t.reshape(-1))

        if c is None:
            c_emb = self.null_color_emb.expand(B, -1)
        else:
            c_emb = self.color_embedding(c)
            if drop_mask is not None:
                c_emb = torch.where(
                    drop_mask[:, None],
                    self.null_color_emb.expand(B, -1),
                    c_emb,
                )

        emb = t_emb + c_emb

        h = self.input_conv(x)
        skips = []

        # 128x128 -> 64x64 -> 32x32 -> 16x16 -> 8x8
        for level, blocks in enumerate(self.encoder_blocks):
            for block in blocks:
                h = block(h, emb)
            if level == 3:
                h = self.encoder_attention(h)
            skips.append(h)
            h = self.downsamples[level](h)

        # Bottleneck
        h = self.middle_block1(h, emb)
        h = self.middle_attention(h)
        h = self.middle_block2(h, emb)

        # 8x8 -> 16x16 -> 32x32 -> 64x64 -> 128x128
        for level, (upsample, blocks) in enumerate(zip(self.upsamples,
                                                       self.decoder_blocks)):
            h = upsample(h)
            h = torch.cat((h, skips.pop()), dim=1)
            for block in blocks:
                h = block(h, emb)
            if level == 0:
                h = self.decoder_attention(h)

        return self.output_conv(h)