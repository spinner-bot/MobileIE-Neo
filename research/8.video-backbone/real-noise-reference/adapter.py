"""Frozen author network and original tiled inference, without package side imports."""
import importlib.util
import sys
from collections.abc import Mapping

from nr_io import BASE,ROOT,VENDOR,digest,read,verify_vendor
import numpy as np
import torch


def source_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def load_reference(device='cpu'):
    verify_vendor()
    architecture=source_module('nr1_original_architecture',VENDOR/'models/pocketdvdnet.py')
    inference=source_module('nr1_original_inference',VENDOR/'workflow/inference.py')
    record=read(BASE/'process/weight001/weight.json')
    path=ROOT/record['path']
    assert path.resolve().is_relative_to('/data/Users/zrh/data/MobileIE-Neo')
    assert path.stat().st_size==record['bytes'] and digest(path)==record['sha256']
    assert set(torch.serialization.get_unsafe_globals_in_checkpoint(path))=={
        'numpy._core.multiarray.scalar','numpy.dtype'}
    with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,np.dtypes.Float64DType]):
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    state=architecture.extract_pocketdvdnet_state_dict(checkpoint)
    assert isinstance(state,Mapping) and all(isinstance(v,torch.Tensor) for v in state.values())
    recipe=read(VENDOR/'configs/paper/pocketdvdnet_recipe.json')
    net=architecture.PocketDVDNet(recipe['recipe'])
    net.load_state_dict(architecture.remap_legacy_pocketdvdnet_state_dict(state),strict=True)
    net.eval().requires_grad_(False)
    assert sum(p.numel() for p in net.parameters())==recipe['parameter_count']==643236
    assert all(torch.isfinite(v).all() for v in net.state_dict().values())
    loaded=dict(record,checkpoint_top_level_keys=list(checkpoint),model_tensor_count=len(state),
        best_psnr_metadata_type=type(checkpoint.get('best_psnr')).__name__,weights_only=True,
        explicit_allowlist=['numpy._core.multiarray.scalar','numpy.dtype','numpy.dtypes.Float64DType'])
    return net.to(device),inference,loaded


def reflected_indices(t,length):
    assert length>=3 and 0<=t<length
    result=[]
    for offset in (-2,-1,0,1,2):
        i=t+offset
        if i<0:i=-i
        elif i>=length:i=2*length-i-2
        result.append(i)
    return result


def center(net,inference,sequence,t,mode):
    assert sequence.ndim==4 and sequence.shape[1]==3 and mode in ('window','self')
    indices=reflected_indices(t,len(sequence)) if mode=='window' else [t]*5
    packed=torch.stack([sequence[i] for i in indices]).reshape(1,15,*sequence.shape[-2:])
    return inference.tiled_forward_center_frame(net,packed)[0]


def denoise(net,inference,sequence,mode='window'):
    return torch.stack([center(net,inference,sequence,t,mode) for t in range(len(sequence))])
