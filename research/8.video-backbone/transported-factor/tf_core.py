"""Matched transported free state with square-offset or one-factor readout.

Known GRU, warp and product components; neither an established method nor an
unbiased/noise-calibrated estimator is implied by this implementation.
"""
import copy
import torch
from torch import nn
import torch.nn.functional as F
from budget_causal_r33 import transport


class FactorState(nn.Module):
    def __init__(self,original,scale,kind='factor'):
        super().__init__();assert kind in ('factor','square')
        self.base=copy.deepcopy(original).requires_grad_(True)
        self.scale=float(scale);self.kind=kind
        self.project=nn.Conv2d(12,8,1)
        self.motion=nn.Sequential(nn.Conv2d(16,16,3,padding=1,groups=16),
            nn.Conv2d(16,8,1),nn.PReLU(8),nn.Conv2d(8,2,1))
        self.gates=nn.Conv2d(16,16,1)
        self.candidate=nn.Sequential(nn.Conv2d(16,16,3,padding=1,groups=16),
            nn.PReLU(16),nn.Conv2d(16,8,1))
        self.readout=nn.Conv2d(8,12,1)
        nn.init.zeros_(self.motion[-1].weight);nn.init.zeros_(self.motion[-1].bias)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)
        assert sum(p.numel() for p in self.parameters())==5193

    def encode(self,low):
        b,t=low.shape[:2]
        return self.base.head.block1(low.flatten(0,1)).unflatten(0,(b,t))

    def embed(self,z):
        return self.project(F.avg_pool2d(z/self.scale,4,4,ceil_mode=True)).tanh()

    def cell(self,p,previous,zero_offset=False):
        if previous is None:previous=p
        fields=2*self.motion(torch.cat([p,previous],dim=1)).tanh()
        if zero_offset:fields=fields*0
        moved,valid=transport(previous,p,fields)
        reset,update=self.gates(torch.cat([p,moved],dim=1)).sigmoid().chunk(2,dim=1)
        candidate=self.candidate(torch.cat([p,reset*moved],dim=1)).tanh()
        return (1-update)*moved+update*candidate,fields,valid

    def deltas(self,z,route='causal',zero_offset=False):
        assert route in ('causal','current')
        b,t,_,h,w=z.shape
        embedded=self.embed(z.flatten(0,1)).unflatten(0,(b,t));state=None;states=[]
        for p in embedded.unbind(1):
            previous=p if route=='current' else state
            state,_,_=self.cell(p,previous,zero_offset);states.append(state)
        states=torch.stack(states,dim=1)
        delta=self.scale*F.interpolate(self.readout(states.flatten(0,1)),size=(h,w),mode='bilinear',align_corners=False)
        return delta.unflatten(0,(b,t)),states

    def head_value(self,z,delta,kind=None):
        kind=self.kind if kind is None else kind
        assert kind in ('factor','square')
        net=self.base
        if kind=='square':return (net.head.weight1*(z+delta))*(net.head.weight2*(z+delta))+net.head.bias
        return (net.head.weight1*z)*(net.head.weight2*(z+2*delta))+net.head.bias

    def decode(self,z,delta,kind=None):
        b,t=z.shape[:2];net=self.base
        value=self.head_value(z.flatten(0,1),delta.flatten(0,1),kind)
        body=net.body(value);channel=net.att(body)
        spatial=net.att1((channel*body).max(1,keepdim=True).values)
        return net.tail((spatial*channel)*body).unflatten(0,(b,t))

    def forward(self,low,route='causal',zero_offset=False,kind=None):
        z=self.encode(low);delta,_=self.deltas(z,route,zero_offset)
        return self.decode(z,delta,kind)


class Streaming:
    def __init__(self,model):self.model=model;self.reset()
    def reset(self):self.state=None;self.key=None
    def step(self,image):
        key=(image.shape,image.dtype,image.device)
        if self.key!=key:self.reset();self.key=key
        z=self.model.encode(image[:,None])[:,0]
        state,_,_=self.model.cell(self.model.embed(z),self.state)
        delta=self.model.scale*F.interpolate(self.model.readout(state),size=z.shape[-2:],mode='bilinear',align_corners=False)
        result=self.model.decode(z[:,None],delta[:,None])[:,0]
        self.state=state.detach().clone();return result
    def state_bytes(self):return 0 if self.state is None else self.state.untyped_storage().nbytes()
