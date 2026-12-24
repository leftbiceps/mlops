"""Standalone service with vectorized ONNX kernels for the pinned ResNet-18."""
import numpy as np
from onnx.reference.ops.op_conv import Conv as ReferenceConv
from onnx.reference.ops.op_max_pool import MaxPool as ReferenceMaxPool

from app import app


class MaxPool(ReferenceMaxPool):
    def _run(self, x, **attrs):
        if not (x.ndim == 4 and x.dtype == np.float32 and attrs["kernel_shape"] == [3, 3] and
                attrs["strides"] == [2, 2] and attrs["pads"] == [1, 1, 1, 1] and
                attrs["auto_pad"] == "NOTSET" and not attrs["ceil_mode"] and
                attrs["dilations"] in (None, [1, 1]) and len(self.onnx_node.output) == 1):
            return super()._run(x, **attrs)
        # Nine strided views. Reduce whole planes instead of looping over pixels.
        padded = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(2, 3))
        windows = windows[:, :, ::2, ::2]
        pooled = windows[..., 0, 0].copy()
        for offset in range(1, 9):
            i, j = divmod(offset, 3)
            np.maximum(pooled, windows[..., i, j], out=pooled)
        return (pooled,)


class Conv(ReferenceConv):
    def _run(self, x, w, bias=None, **attrs):
        if not (x.ndim == 4 and x.shape[0] == 1 and attrs["group"] == 1 and
                attrs["dilations"] == [1, 1] and attrs["auto_pad"] == "NOTSET"):
            return super()._run(x, w, bias, **attrs)
        top, left, bottom, right = attrs["pads"]
        if any(attrs["pads"]):
            x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)))
        sy, sx = attrs["strides"]
        patches = np.lib.stride_tricks.sliding_window_view(x[0], w.shape[2:], axis=(1, 2))
        patches = patches[:, ::sy, ::sx]
        height, width = patches.shape[1:3]
        # Align the C, kH, kW dimensions with the ONNX kernel, then call BLAS.
        cols = patches.transpose(0, 3, 4, 1, 2).reshape(-1, height * width)
        result = w.reshape(w.shape[0], -1) @ cols
        if bias is not None:
            result += bias.reshape(-1, 1)
        return (result.reshape(1, w.shape[0], height, width),)


# The HTTP server and weights are shared. Each in-flight request has its own tensors.
app.state.onnx_ops = [Conv, MaxPool]
app.state.parallelism = 4
