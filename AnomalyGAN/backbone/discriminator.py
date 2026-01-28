import torch
from torch import nn
import torch.nn.functional as F

class LocalSubnet(nn.Module):
    def __init__(self, in_channels):
        super(LocalSubnet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # adaptive pool -> flatten -> fc to 1024
        self.pool = nn.AdaptiveAvgPool2d((1, 1))   # collapse spatial dims
        self.fc = nn.Linear(512, 1024)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x).view(x.size(0), -1)  # (B, 512)
        x = self.fc(x)                        # (B, 1024)
        return x

class GlobalSubnet(nn.Module):
    def __init__(self, in_channels):
        super(GlobalSubnet, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer6 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.layer7 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=5, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        )
        # adaptive pool and fc
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(512, 1024)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.pool(x).view(x.size(0), -1)   # (B,512)
        x = self.fc(x)                         # (B,1024)
        return x

class Discriminator(nn.Module):
    def __init__(self, in_channels = 3):
        super(Discriminator, self).__init__()
        self.local_net = LocalSubnet(in_channels)
        self.global_net = GlobalSubnet(in_channels)
        self.final = nn.Linear(1024*2, 1)  # concat 1024+1024 -> 2048 -> 1

    def forward(self, local_input, global_input):
        # local_input: (B, C, 64, 64) crop; global_input: (B, C, 512, 512) full image
        local_feat = self.local_net(local_input)    # (B,1024)
        global_feat = self.global_net(global_input) # (B,1024)
        combined = torch.cat((local_feat, global_feat), dim=1)  # (B,2048)
        validity = self.final(combined)  # (B,1) raw logits
        return validity
