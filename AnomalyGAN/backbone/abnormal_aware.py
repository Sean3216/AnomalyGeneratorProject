import torch
import torch.nn as nn
import torch.nn.functional as F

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

class AbnormalAwareNetwork(nn.Module):
    """
    Small 7-layer conv net used as Abnormal-Aware feature extractor.
    Returns the feature maps after conv2, conv5, conv7 (i.e. ReLU_2, ReLU_5, ReLU_7).
    - in_channels: channel of input crops (usually 3)
    - use_instance_norm: True -> InstanceNorm2d (recommended for small batches)
    """
    def __init__(self, in_channels=3, use_instance_norm=False):
        super().__init__()
        Norm = nn.InstanceNorm2d #if use_instance_norm else nn.BatchNorm2d

        self.conv_1 = self.conv_block(in_channels, 64, Norm=Norm)
        self.conv_2 = self.conv_block(64, 64, Norm=Norm)    # -> ReLU_2 (sf_1)
        self.conv_3 = self.conv_block(64, 128, Norm=Norm)
        self.conv_4 = self.conv_block(128, 128, Norm=Norm)
        self.conv_5 = self.conv_block(128, 128, Norm=Norm)  # -> ReLU_5 (sf_2)
        self.conv_6 = self.conv_block(128, 256, Norm=Norm)
        self.conv_7 = self.conv_block(256, 256, Norm=Norm)  # -> ReLU_7 (sf_3)

        # weight init
        # self.apply(weights_init_normal)

    def conv_block(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, Norm=nn.BatchNorm2d):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            Norm(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        """
        x: (B, C, H, W) e.g. (B,3,64,64)
        returns: [feat_relu2, feat_relu5, feat_relu7] as list of tensors
        """
        x = self.conv_1(x)
        sf_1 = self.conv_2(x)        # ReLU_2
        x = self.conv_3(sf_1)
        x = self.conv_4(x)
        sf_2 = self.conv_5(x)        # ReLU_5
        x = self.conv_6(sf_2)
        sf_3 = self.conv_7(x)        # ReLU_7
        return [sf_1, sf_2, sf_3]

    # def freeze(self):
    #     """Freeze parameters (useful if you want fixed perceptual features)."""
    #     for p in self.parameters():
    #         p.requires_grad = False
    #     self.eval()

    # def unfreeze(self):
    #     for p in self.parameters():
    #         p.requires_grad = True
    #     self.train()
