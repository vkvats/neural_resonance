import torch 
import torch.nn as nn 
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
from typing import Callable, Any, Optional, Tuple, List
from torch import nn, Tensor
# from ssim_attention import *

############################### Inception model ############################

class BasicConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, **kwargs: Any) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)
    
class InceptionBlockA(nn.Module):
    def __init__(
        self, in_channels, outchannels, 
    ):
        super(InceptionBlockA, self).__init__()
        self.branch1x1 = BasicConv2d(in_channels, outchannels, kernel_size=1)

        self.branch5x5_1 = BasicConv2d(in_channels, outchannels, kernel_size=1)
        self.branch5x5_2 = BasicConv2d(outchannels, outchannels, kernel_size=5, padding=2)

        self.branch3x3dbl_1 = BasicConv2d(in_channels, outchannels, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(outchannels, outchannels, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = BasicConv2d(outchannels, outchannels, kernel_size=3, padding=1)

        self.branch_pool = BasicConv2d(in_channels, outchannels, kernel_size=1)

    def _forward(self, x: Tensor) -> List[Tensor]:
        branch1x1 = self.branch1x1(x)

        branch5x5 = self.branch5x5_1(x)
        branch5x5 = self.branch5x5_2(branch5x5)

        branch3x3dbl = self.branch3x3dbl_1(x)
        branch3x3dbl = self.branch3x3dbl_2(branch3x3dbl)
        branch3x3dbl = self.branch3x3dbl_3(branch3x3dbl)

        branch_pool = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        branch_pool = self.branch_pool(branch_pool)

        outputs = [branch1x1, branch5x5, branch3x3dbl, branch_pool]
        return outputs

    def forward(self, x: Tensor) -> Tensor:
        outputs = self._forward(x)
        return torch.cat(outputs, 1)

class MNISTInception(nn.Module):
    def __init__(self):
        super(MNISTInception, self).__init__()
        self.conv1 = BasicConv2d(1, 8, kernel_size=3, padding=1)
        self.inception1 = InceptionBlockA(in_channels=8, 
                                          outchannels=8)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.inception2 = InceptionBlockA(in_channels=32, 
                                          outchannels=32)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.inception3 = InceptionBlockA(in_channels=128, 
                                          outchannels=64)
        self.fc = nn.Linear(256 * 7 * 7, 10)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x, softmax=True, eval_=False):
        x = self.conv1(x)
        x = self.inception1(x)
        x_pool1 = self.maxpool1(x)
        x = self.inception2(x_pool1)
        x_pool2 = self.maxpool2(x)
        x3 = self.inception3(x_pool2)
        x = torch.flatten(x3, 1)
        x = self.fc(x)
        if softmax: 
            x = self.softmax(x)
        return x if not eval_ else (x, x3, x_pool2)
    
