"""Experimental local detail correction. Original IAN remains unchanged.

This prototype is an engineering hypothesis, not a verified new method.
"""
import torch
from torch import nn
from torch.nn import functional as F

class DetailRefiner(nn.Module):
    def __init__(self, channels=16, use_gate=True, use_highpass=True, bound=0.2):
        super().__init__()
        self.use_gate, self.use_highpass, self.bound = use_gate, use_highpass, bound
        self.features = nn.Sequential(nn.Conv2d(6, channels, 3, padding=1),nn.ReLU(),
                                      nn.Conv2d(channels, channels, 3, padding=2,dilation=2),nn.ReLU())
        self.correction = nn.Conv2d(channels,3,3,padding=1)
        self.gate = nn.Conv2d(channels,1,1)
        nn.init.zeros_(self.correction.weight);nn.init.zeros_(self.correction.bias)
    def forward(self, source, baseline, return_maps=False):
        f=self.features(torch.cat([source,baseline],dim=1))
        delta=torch.tanh(self.correction(f))
        if self.use_highpass:
            delta=delta-F.avg_pool2d(F.pad(delta,(2,2,2,2),mode='reflect'),5,stride=1)
        gate=torch.sigmoid(self.gate(f)) if self.use_gate else torch.ones_like(delta[:,:1])
        delta=self.bound*gate*delta
        result=baseline+delta
        return (result,gate,delta) if return_maps else result

def gradient_l1(pred,target):
    return ((pred[...,1:]-pred[...,:-1])-(target[...,1:]-target[...,:-1])).abs().mean()+\
           ((pred[...,1:,:]-pred[...,:-1,:])-(target[...,1:,:]-target[...,:-1,:])).abs().mean()
