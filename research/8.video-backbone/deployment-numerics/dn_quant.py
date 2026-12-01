"""One standard mixed QDQ profile; calibration session thread limit only is adapted."""
from collections import Counter
import onnx
from onnx import TensorProto
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader,CalibrationMethod,QuantFormat,QuantType,quantize_static
from onnxruntime.quantization import calibrate
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch
from dn_io import ROOT,append,digest,options,session,write


def export_and_qualify(model,seed,assets,out,counts):
    raw=assets/f'seed{seed}-raw-export.onnx';fp32=assets/f'seed{seed}-FP32.onnx'
    def trace_hook(module,args):counts['export_trace_calls']+=1
    handle=model.register_forward_pre_hook(trace_hook)
    try:
        torch.onnx.export(model,torch.zeros(1,3,128,128),str(raw),opset_version=17,dynamo=False,
            input_names=['input'],output_names=['output'],do_constant_folding=True,
            dynamic_axes={'input':{0:'N',2:'H',3:'W'},'output':{0:'N',2:'H',3:'W'}})
    finally:handle.remove()
    quant_pre_process(str(raw),str(fp32),skip_optimization=True,skip_symbolic_shape=True)
    graph=onnx.load(fp32);onnx.checker.check_model(graph)
    assert sum(n.op_type=='Conv' for n in graph.graph.node)==6
    runtime=session(fp32);rng=torch.Generator().manual_seed(2910);checks=[]
    with torch.inference_mode():
        for h,w in ((32,40),(128,128)):
            image=torch.rand((1,3,h,w),generator=rng)*.2
            expected=model(image).numpy();counts['qualification_PyTorch_images']+=1
            actual=runtime.run(['output'],{'input':image.numpy()})[0];counts['qualification_ORT_images']+=1
            import numpy as np
            error=float(np.max(np.abs(actual-expected)))
            checks.append(dict(shape=list(image.shape),max_abs_error=error,
                passed=actual.shape==expected.shape and bool(np.isfinite(actual).all()) and error<=2e-4))
    write(out/f'seed{seed}-qualification.json',dict(seed=seed,checks=checks,passed=all(c['passed'] for c in checks),
        original_parameters=sum(p.numel() for p in model.parameters()),FP32_nodes=dict(Counter(n.op_type for n in graph.graph.node))))
    assert all(c['passed'] for c in checks),'FP32 conversion qualification failed; preserve result'
    return fp32


class Frames(CalibrationDataReader):
    def __init__(self,images,counts):self.images=iter(images);self.counts=counts
    def get_next(self):
        image=next(self.images,None)
        if image is None:return None
        self.counts['calibration_ORT_images']+=1
        return {'input':image}


def quantize(fp32,seed,images,assets,out,counts):
    target=assets/f'seed{seed}-INT8-QDQ.onnx'
    original=calibrate.CalibraterBase.create_inference_session;bounded_sessions=[]
    def bounded_session(self):
        self.infer_session=ort.InferenceSession(str(self.augmented_model_path),
            sess_options=options(calibration=True),providers=['CPUExecutionProvider'])
        bounded_sessions.append(dict(intra_op=2,inter_op=1,sequential=True,graph_optimization='disabled',provider='CPUExecutionProvider'))
    calibrate.CalibraterBase.create_inference_session=bounded_session
    try:
        quantize_static(str(fp32),str(target),Frames(images,counts),quant_format=QuantFormat.QDQ,
            op_types_to_quantize=['Conv'],per_channel=True,reduce_range=False,
            activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,calibration_providers=['CPUExecutionProvider'],
            extra_options={'WeightSymmetric':True,'ActivationSymmetric':False,'CalibMaxIntermediateOutputs':1})
    finally:calibrate.CalibraterBase.create_inference_session=original
    assert bounded_sessions,'Calibration session did not use the explicit thread bound'
    graph=onnx.load(target);onnx.checker.check_model(graph)
    producers={v:n for n in graph.graph.node for v in n.output}
    initializers={r.name:r for r in graph.graph.initializer};convs=[]
    for n in graph.graph.node:
        if n.op_type!='Conv':continue
        weight=producers[n.input[1]];activation=producers[n.input[0]]
        assert weight.op_type==activation.op_type=='DequantizeLinear'
        w=initializers[weight.input[0]];scale=initializers[weight.input[1]]
        zero=initializers[activation.input[2]]
        axis=next(a.i for a in weight.attribute if a.name=='axis')
        assert w.data_type==TensorProto.INT8 and zero.data_type==TensorProto.INT8 and axis==0
        assert list(scale.dims)==[w.dims[0]]
        convs.append(dict(name=n.name,weight_name=w.name,weight_shape=list(w.dims),
            weight_storage='INT8',activation_storage='INT8',weight_quant_axis=axis,weight_scale_shape=list(scale.dims)))
    assert len(convs)==6
    write(out/f'seed{seed}-quantization.json',dict(seed=seed,bounded_calibration_sessions=bounded_sessions,
        quantized_convs=convs,nodes=dict(Counter(n.op_type for n in graph.graph.node)),
        all_other_ops_not_claimed_integer=True,profile='S8S8 Conv-only per-channel-weight/static-per-tensor-activation MinMax QDQ'))
    for kind,path in (('FP32',fp32),('INT8_QDQ',target)):
        append(out/'model-manifest.jsonl',dict(seed=seed,kind=kind,path=str(path.relative_to(ROOT)),
            sha256=digest(path),bytes=path.stat().st_size,unique_final=True,phone_or_delegate_tested=False))
    return target
