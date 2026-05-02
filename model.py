import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super(ResidualBlock, self).__init__()
        # The error log shows "block.1" and "block.5" are missing
        # but "block.0" and "block.3" are unexpected.
        # This implies the saved model used this exact sequence:
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),         # block.0
            nn.Conv2d(channels, channels, kernel_size=3), # block.1
            nn.InstanceNorm2d(channels),   # block.2
            nn.ReLU(inplace=True),         # block.3
            nn.ReflectionPad2d(1),         # block.4
            nn.Conv2d(channels, channels, kernel_size=3), # block.5
            nn.InstanceNorm2d(channels),   # block.6
        )

    def forward(self, x):
        return x + self.block(x)

class Generator(nn.Module):
    def __init__(self, num_residuals=6):
        super(Generator, self).__init__()
        
        modules = [
            nn.ReflectionPad2d(3),         # net.0
            nn.Conv2d(3, 64, kernel_size=7, padding=0), # net.1
            nn.InstanceNorm2d(64),         # net.2
            nn.ReLU(inplace=True),         # net.3
            
            # Downsampling
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # net.4
            nn.InstanceNorm2d(128),        # net.5
            nn.ReLU(inplace=True),         # net.6
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), # net.7
            nn.InstanceNorm2d(256),        # net.8
            nn.ReLU(inplace=True),         # net.9
        ]

        # Residual blocks (net.10 to net.15)
        for _ in range(num_residuals):
            modules.append(ResidualBlock(256))

        # Upsampling
        modules += [
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1), # net.16
            nn.InstanceNorm2d(128),        # net.17
            nn.ReLU(inplace=True),         # net.18
            
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1), # net.19
            nn.InstanceNorm2d(64),         # net.20
            nn.ReLU(inplace=True),         # net.21
            
            nn.ReflectionPad2d(3),         # net.22
            nn.Conv2d(64, 3, kernel_size=7, padding=0), # net.23
            nn.Tanh(),                     # net.24
        ]

        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)