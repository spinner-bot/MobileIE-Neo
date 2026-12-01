"""Supervised marginal clean-feature surrogate, with partial first-square readout.

Neither an exact joint posterior nor full-network ADF. No empirical noise-moment
cache, physical variance calibration or original-operator claim is made here.
"""
import copy
import math

import torch
from torch import nn
import torch.nn.functional as F


class FeatureModel(nn.Module):
    def __init__(self,original,scale,moment=False):
        super().__init__()
        self.net=copy.deepcopy(original).requires_grad_(True)
        self.net.head.block1.requires_grad_(False)
        self.scale=float(scale);self.moment=bool(moment);self.floor=1e-4
        self.predictor=nn.Sequential(nn.Conv2d(36,36,3,padding=1,groups=36),nn.PReLU(36),
            nn.Conv2d(36,24,1),nn.PReLU(24),nn.Conv2d(24,24,1))
        with torch.no_grad():
            first,last=self.predictor[0],self.predictor[-1]
            first.weight.zero_();first.weight[:,0,1,1]=1;first.bias.zero_()
            last.weight.zero_();last.bias.zero_()
            last.bias[12:]=math.log(math.expm1(1-self.floor))
            if moment:
                self.net.head.bias.sub_(self.net.head.weight1*self.net.head.weight2*self.scale**2)
        assert sum(p.numel() for p in self.parameters())==5983
        assert sum(p.numel() for p in self.parameters() if p.requires_grad)==3751

    def encode(self,low):
        b,t,_,h,w=low.shape
        return self.net.head.block1(low.flatten(0,1)).unflatten(0,(b,t))/self.scale

    @staticmethod
    def pack(z,route):
        assert route in ('current','temporal') and z.ndim==5 and z.shape[2]==12
        if route=='current':return torch.cat([z,z,z],dim=2)
        padded=torch.cat([z[:,:1].expand(-1,2,-1,-1,-1),z],dim=1)
        return torch.cat([padded[:,:-2],padded[:,1:-1],padded[:,2:]],dim=2)

    def distribution(self,z,route):
        b,t,_,h,w=z.shape
        prediction=self.predictor(self.pack(z,route).flatten(0,1)).unflatten(0,(b,t))
        return z+prediction[:,:,:12],F.softplus(prediction[:,:,12:])+self.floor

    def decode(self,mean,variance,zero_variance=False):
        b,t,_,h,w=mean.shape
        z=self.scale*mean.flatten(0,1);net=self.net
        value=(net.head.weight1*z)*(net.head.weight2*z)+net.head.bias
        if self.moment and not zero_variance:
            value=value+(net.head.weight1*net.head.weight2)*self.scale**2*variance.flatten(0,1)
        body=net.body(value);channel=net.att(body)
        spatial=net.att1((channel*body).max(1,keepdim=True).values)
        return net.tail((spatial*channel)*body).unflatten(0,(b,t))

    def forward(self,low,route='temporal'):
        mean,variance=self.distribution(self.encode(low),route)
        return self.decode(mean,variance)


def clean_label(model,target,domain):
    if domain!='SYN':raise ValueError('No calibrated clean-low latent label exists for ND')
    with torch.no_grad():return model.encode(target.clamp(0,1).pow(2.2)*.35)


def marginal_nll(mean,variance,target):
    return .5*((mean-target).square()/variance+variance.log()).mean()


class Streaming:
    def __init__(self,model,route='temporal'):
        self.model=model;self.route=route;self.reset()

    def reset(self):self.past=[];self.key=None

    def step(self,image):
        key=(image.shape,image.dtype,image.device)
        if self.key!=key:self.reset();self.key=key
        z=self.model.encode(image[:,None])[:,0]
        if not self.past:self.past=[z.detach().clone(),z.detach().clone()]
        packed=torch.cat([z,z,z] if self.route=='current' else [*self.past,z],dim=1)
        prediction=self.model.predictor(packed)
        mean=z+prediction[:,:12]
        variance=F.softplus(prediction[:,12:])+self.model.floor
        result=self.model.decode(mean[:,None],variance[:,None])[:,0]
        self.past=[self.past[-1],z.detach().clone()]
        return result

    def state_bytes(self):return sum(t.untyped_storage().nbytes() for t in self.past)
