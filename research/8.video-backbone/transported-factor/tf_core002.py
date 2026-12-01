"""Algebraically identical TF1 readouts with explicit shared FP32 base/cross terms."""
from tf_core import FactorState as OriginalFactorState,Streaming


class FactorState(OriginalFactorState):
    def head_value(self,z,delta,kind=None):
        kind=self.kind if kind is None else kind
        assert kind in ('factor','square')
        net=self.base
        base=(net.head.weight1*z)*(net.head.weight2*z)+net.head.bias
        cross=2*(net.head.weight1*z)*(net.head.weight2*delta)
        factor=base+cross
        if kind=='factor':return factor
        return factor+(net.head.weight1*delta)*(net.head.weight2*delta)
