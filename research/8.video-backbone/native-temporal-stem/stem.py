"""Ordinary causal three-tap input convolution, not a novel operator."""
import copy
import torch
from torch import nn


def make(original,temporal):
    net=copy.deepcopy(original).requires_grad_(True)
    if temporal:
        source=net.head.block1[0]
        assert isinstance(source,nn.Conv2d) and source.weight.shape==(12,3,5,5)
        layer=nn.Conv2d(9,12,5,padding=2,bias=True)
        with torch.no_grad():
            layer.weight.zero_();layer.weight[:,6:].copy_(source.weight)
            layer.bias.copy_(source.bias)
        net.head.block1[0]=layer
    assert sum(p.numel() for p in net.parameters())==(5875 if temporal else 4075)
    return net


def pack(clip,mode):
    assert clip.ndim==5 and clip.shape[2]==3 and mode in ('self','causal')
    if mode=='self':return torch.cat([clip,clip,clip],dim=2)
    second=torch.cat([clip[:,:1].expand(-1,2,-1,-1,-1),clip],dim=1)
    return torch.cat([second[:,:-2],second[:,1:-1],second[:,2:]],dim=2)


def sequence(net,clip,mode):
    batch,time,_,height,width=clip.shape
    value=clip if mode=='plain' else pack(clip,mode)
    return net(value.flatten(0,1)).unflatten(0,(batch,time))


def fold_self(net):
    folded=copy.deepcopy(net);source=folded.head.block1[0]
    layer=nn.Conv2d(3,12,5,padding=2,bias=True)
    with torch.no_grad():
        layer.weight.copy_(source.weight.reshape(12,3,3,5,5).sum(1))
        layer.bias.copy_(source.bias)
    folded.head.block1[0]=layer
    return folded


class Streaming:
    def __init__(self,net):self.net=net;self.reset()

    def reset(self):self.past=[];self.shape=None

    def step(self,image):
        assert image.ndim==4 and image.shape[1]==3
        key=(image.shape,image.dtype,image.device)
        if self.shape!=key:self.reset();self.shape=key
        if not self.past:self.past=[image.detach().clone(),image.detach().clone()]
        result=self.net(torch.cat([*self.past,image],dim=1))
        self.past=[self.past[-1],image.detach().clone()]
        return result

    def state_bytes(self):return sum(t.untyped_storage().nbytes() for t in self.past)
