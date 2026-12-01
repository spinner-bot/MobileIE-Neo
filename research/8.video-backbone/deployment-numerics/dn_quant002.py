"""Execution-only repair: retain calibration extrema until standard MinMax reduction."""
import dn_quant as original


def quantize(*args,**kwargs):
    standard=original.quantize_static
    def retain_intermediates(*pos,**named):
        extra=dict(named['extra_options'])
        assert extra.pop('CalibMaxIntermediateOutputs')==1
        named['extra_options']=extra
        return standard(*pos,**named)
    original.quantize_static=retain_intermediates
    try:return original.quantize(*args,**kwargs)
    finally:original.quantize_static=standard
