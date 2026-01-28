import torch
from torch import nn
import torch.nn.functional as F

# weight init
# def weights_init_normal(m, std=0.02):
#     classname = m.__class__.__name__
#     if classname.find('Conv') != -1:
#         if hasattr(m, 'weight') and m.weight is not None:
#             nn.init.normal_(m.weight.data, 0.0, std)
#         if hasattr(m, 'bias') and m.bias is not None:
#             nn.init.constant_(m.bias.data, 0.0)
#     elif classname.find('BatchNorm') != -1 or classname.find('InstanceNorm') != -1:
#         if hasattr(m, 'weight') and m.weight is not None:
#             nn.init.normal_(m.weight.data, 1.0, std)
#         if hasattr(m, 'bias') and m.bias is not None:
#             nn.init.constant_(m.bias.data, 0.0)

class DownConv(nn.Module):
    """Downsampling conv: Conv2d(k=4,s=2,p=1) -> InstanceNorm -> LeakyReLU"""
    def __init__(self, in_ch, out_ch, use_norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)]
        if use_norm:
            layers.append(nn.InstanceNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

class UpBlock(nn.Module):
    """
    Upsample (transpose conv) then concat with skip and reduce channels:
      - deconv: ConvTranspose2d(in_ch, out_ch, k=4,s=2,p=1)
      - concat with skip (skip_ch)
      - conv_reduce: Conv2d(out_ch + skip_ch -> out_ch, k=3,s=1,p=1)
    """
    def __init__(self, in_ch, skip_ch, out_ch, use_norm=True, dropout=0.0):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_ch) if use_norm else nn.Identity()
        self.act1 = nn.ReLU(inplace=True)
        # conv to reduce concatenated channels back to out_ch
        self.conv_reduce = nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_ch) if use_norm else nn.Identity()
        self.act2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x, skip):
        x = self.deconv(x)       # upsample
        x = self.norm1(x)
        x = self.act1(x)
        # ensure spatial sizes match (they should if Conv/Deconv params are symmetrical)
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            # fallback: center-crop or resize skip to x's spatial dims
            # prefer bilinear resize for skip to avoid losing channels
            skip = F.interpolate(skip, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv_reduce(x)
        x = self.norm2(x)
        x = self.act2(x)
        x = self.dropout(x)
        return x

class UNet(nn.Module):
    """
    UNet generator for image-to-image (takes 4-channel input (RGB+mask) -> 3-channel RGB out).
    Symmetric down/upsampling with skip connections. Works for H,W = multiples of 32 (e.g., 512).
    """
    def __init__(self, in_channels=4, out_channels=3, base_ch=64):
        super().__init__()
        b = base_ch
        # Encoder (down)
        self.enc1 = DownConv(in_channels, b, use_norm=False)  # don't norm first layer (as pix2pix)
        self.enc2 = DownConv(b, b*2)
        self.enc3 = DownConv(b*2, b*4)
        self.enc4 = DownConv(b*4, b*8)
        self.enc5 = DownConv(b*8, b*8)  # deepest (keeps b*8)
        # Bottleneck conv (no down)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(b*8, b*8, kernel_size=3, stride=1, padding=1, bias=False),
            nn.InstanceNorm2d(b*8),
            nn.ReLU(inplace=True)
        )

        # Decoder (ups) with matching skip channels
        self.up5 = UpBlock(b*8, b*8, b*8, dropout=0.5)  # input: bottleneck (b*8), skip: enc5 (b*8)
        self.up4 = UpBlock(b*8, b*8, b*4, dropout=0.5)  # skip: enc4 (b*8)
        self.up3 = UpBlock(b*4, b*4, b*2)
        self.up2 = UpBlock(b*2, b*2, b)
        self.up1 = UpBlock(b, b, b)   # skip: enc1 has b channels

        # final conv -> RGB
        self.final = nn.Sequential(
            nn.Conv2d(b, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh()
        )

        # weight init
        # self.apply(weights_init_normal)

    def forward(self, x):
        # x: (B, in_channels, H, W)
        e1 = self.enc1(x)  # (B, b, H/2, W/2)
        e2 = self.enc2(e1) # (B,2b,H/4,W/4)
        e3 = self.enc3(e2) # (B,4b,H/8,W/8)
        e4 = self.enc4(e3) # (B,8b,H/16,W/16)
        e5 = self.enc5(e4) # (B,8b,H/32,W/32)

        bneck = self.bottleneck(e5)  # (B,8b,H/32,W/32)

        d5 = self.up5(bneck, e5)      # (B,8b,H/16,W/16)
        d4 = self.up4(d5, e4)         # (B,4b,H/8,W/8)
        d3 = self.up3(d4, e3)         # (B,2b,H/4,W/4)
        d2 = self.up2(d3, e2)         # (B,b,H/2,W/2)
        d1 = self.up1(d2, e1)         # (B,b,H,W)

        out = self.final(d1)          # (B, out_channels, H, W)
        return out
