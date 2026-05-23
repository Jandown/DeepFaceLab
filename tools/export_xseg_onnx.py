"""Convert a DeepFaceLab XSeg ``.npy`` weight file into an ONNX model.

The ``.npy`` files DeepFaceLab writes for XSeg are actually pickled ``dict``s
mapping weight paths (e.g. ``"conv01/conv/weight:0"``) to NumPy arrays. This
script reads such a file and constructs an equivalent ONNX graph for the
XSeg U-Net described in ``core/leras/models/XSeg.py``, without requiring
TensorFlow.

The resulting graph uses the NCHW layout (the ONNX convention) and the
ConvTranspose nodes are emitted with symmetric pads + ``output_padding`` so
they run on the onnxruntime CUDA execution provider without falling back to
CPU.  As a safety net the exporter also runs
``fix_convtranspose_asymmetric_pads`` on the finished graph.

Usage:

    python -m tools.export_xseg_onnx XSeg_256.npy XSeg_256.onnx
    python -m tools.export_xseg_onnx XSeg_256.npy XSeg_256.onnx \
            --resolution 256 --base-ch 32 --batch 0 --opset 13

When ``--batch 0`` (the default) the batch dimension is left dynamic
(``'N'``); a positive integer fixes it.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

try:
    from .fix_convtranspose_pads import fix_convtranspose_asymmetric_pads
except ImportError:  # pragma: no cover - allow running as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fix_convtranspose_pads import fix_convtranspose_asymmetric_pads


# -- BlurPool ---------------------------------------------------------------
# These match ``core/leras/layers/BlurPool.py`` exactly.
_BLURPOOL_1D: Dict[int, np.ndarray] = {
    1: np.array([1.0], dtype=np.float64),
    2: np.array([1.0, 1.0], dtype=np.float64),
    3: np.array([1.0, 2.0, 1.0], dtype=np.float64),
    4: np.array([1.0, 3.0, 3.0, 1.0], dtype=np.float64),
    5: np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64),
    6: np.array([1.0, 5.0, 10.0, 10.0, 5.0, 1.0], dtype=np.float64),
    7: np.array([1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0], dtype=np.float64),
}


def _blurpool_kernel(channels: int, filt_size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Return a depthwise (channels, 1, filt_size, filt_size) blur kernel and
    the explicit (pad_begin, pad_end) used by DFL's BlurPool."""
    a = _BLURPOOL_1D[filt_size]
    a = a[:, None] * a[None, :]
    a = a / a.sum()
    a = a.astype(np.float32)
    kernel = np.broadcast_to(a[None, None, :, :], (channels, 1, filt_size, filt_size)).copy()
    pad_begin = int((filt_size - 1) // 2)
    pad_end = int(np.ceil((filt_size - 1) / 2))
    return kernel, (pad_begin, pad_end)


# -- Weight book -----------------------------------------------------------


class WeightBook:
    """Look up weights from the pickled XSeg ``.npy`` dict.

    The keys saved by DeepFaceLab end with ``":0"`` (the TensorFlow tensor
    output index); we accept both forms so the tool also works on files that
    have been re-pickled without the suffix.
    """

    def __init__(self, raw: Dict[str, np.ndarray]):
        normalised: Dict[str, np.ndarray] = {}
        for key, value in raw.items():
            base = key.split(":", 1)[0]
            normalised[base] = np.asarray(value)
            normalised[key] = np.asarray(value)
        self._weights = normalised

    def get(self, path: str) -> np.ndarray:
        if path in self._weights:
            return self._weights[path]
        if (path + ":0") in self._weights:
            return self._weights[path + ":0"]
        raise KeyError(f"weight not found in npy: {path!r}")


# -- Graph builder ---------------------------------------------------------


class _Builder:
    def __init__(self, weights: WeightBook):
        self.weights = weights
        self.nodes: List[onnx.NodeProto] = []
        self.inits: List[onnx.TensorProto] = []
        self._used_names: set = set()

    # ---- initializers --------------------------------------------------

    def _claim(self, name: str) -> str:
        candidate = name
        i = 0
        while candidate in self._used_names:
            i += 1
            candidate = f"{name}__{i}"
        self._used_names.add(candidate)
        return candidate

    def add_initializer(self, name: str, array: np.ndarray) -> str:
        name = self._claim(name)
        array = np.ascontiguousarray(array.astype(np.float32))
        self.inits.append(numpy_helper.from_array(array, name=name))
        return name

    def add_int64_initializer(self, name: str, values: Sequence[int]) -> str:
        name = self._claim(name)
        tensor = helper.make_tensor(
            name=name,
            data_type=TensorProto.INT64,
            dims=[len(values)],
            vals=list(values),
        )
        self.inits.append(tensor)
        return name

    # ---- nodes ---------------------------------------------------------

    def node(
        self,
        op: str,
        inputs: Sequence[str],
        output_base: str,
        *,
        node_name: Optional[str] = None,
        **attrs,
    ) -> str:
        output = self._claim(output_base)
        node_name = node_name or output
        # avoid colliding names on the node itself
        node_name = self._claim_node_name(node_name)
        self.nodes.append(
            helper.make_node(op, inputs=list(inputs), outputs=[output], name=node_name, **attrs)
        )
        return output

    _node_names: set = None  # type: ignore[assignment]

    def _claim_node_name(self, base: str) -> str:
        if self._node_names is None:
            self._node_names = set()
        candidate = base
        i = 0
        while candidate in self._node_names:
            i += 1
            candidate = f"{base}__node{i}"
        self._node_names.add(candidate)
        return candidate

    # ---- composite layers ---------------------------------------------

    def conv2d(
        self,
        x: str,
        prefix: str,
        kernel: int = 3,
        stride: int = 1,
        pad: Optional[int] = None,
    ) -> str:
        """DFL ``Conv2D`` with ``padding='SAME'``.

        Weight layout in DFL: ``(kH, kW, in_ch, out_ch)``.
        ONNX wants ``(out_ch, in_ch, kH, kW)``.
        """
        if pad is None:
            pad = ((kernel - 1) * 1 + 1) // 2  # dilation = 1
        w = self.weights.get(f"{prefix}/weight").transpose(3, 2, 0, 1)
        b = self.weights.get(f"{prefix}/bias")
        w_name = self.add_initializer(f"{prefix}/weight", w)
        b_name = self.add_initializer(f"{prefix}/bias", b)
        return self.node(
            "Conv",
            [x, w_name, b_name],
            f"{prefix}/Conv",
            kernel_shape=[kernel, kernel],
            strides=[stride, stride],
            pads=[pad, pad, pad, pad],
            dilations=[1, 1],
            group=1,
        )

    def conv2d_transpose(
        self,
        x: str,
        prefix: str,
        kernel: int = 3,
        stride: int = 2,
    ) -> str:
        """DFL ``Conv2DTranspose`` with ``padding='SAME'``.

        TF SAME ConvTranspose with ``output = input * stride`` is equivalent
        to ONNX ConvTranspose with:

            pads = [(k - 1) // 2] * 4
            output_padding = [stride + 2 * pad - k] * 2

        For the XSeg kernel=3, stride=2 case this gives the symmetric
        ``pads=[1,1,1,1], output_padding=[1,1]`` that cuDNN accepts.

        Weight layout in DFL: ``(kH, kW, out_ch, in_ch)``.
        ONNX wants ``(in_ch, out_ch, kH, kW)``.
        """
        pad = (kernel - 1) // 2
        output_padding = stride + 2 * pad - kernel
        if output_padding < 0:
            raise ValueError(
                f"Cannot map TF SAME ConvTranspose to symmetric ONNX pads for "
                f"kernel={kernel} stride={stride}"
            )
        w = self.weights.get(f"{prefix}/weight").transpose(3, 2, 0, 1)
        b = self.weights.get(f"{prefix}/bias")
        w_name = self.add_initializer(f"{prefix}/weight", w)
        b_name = self.add_initializer(f"{prefix}/bias", b)
        return self.node(
            "ConvTranspose",
            [x, w_name, b_name],
            f"{prefix}/ConvTranspose",
            kernel_shape=[kernel, kernel],
            strides=[stride, stride],
            pads=[pad, pad, pad, pad],
            output_padding=[output_padding, output_padding],
            dilations=[1, 1],
            group=1,
        )

    def frnorm2d(self, x: str, prefix: str, channels: int) -> str:
        """DFL ``FRNorm2D``: ``x * weight / sqrt(mean(x^2) + |eps|) + bias``.

        Mean is taken over the spatial axes (H, W) -- axes [2, 3] for NCHW.
        """
        weight = self.weights.get(f"{prefix}/weight").reshape(1, channels, 1, 1)
        bias = self.weights.get(f"{prefix}/bias").reshape(1, channels, 1, 1)
        eps = self.weights.get(f"{prefix}/eps").reshape(-1)
        w_name = self.add_initializer(f"{prefix}/weight", weight)
        b_name = self.add_initializer(f"{prefix}/bias", bias)
        eps_name = self.add_initializer(f"{prefix}/eps", eps)

        sq = self.node("Mul", [x, x], f"{prefix}/sq")
        nu2 = self.node(
            "ReduceMean",
            [sq],
            f"{prefix}/nu2",
            axes=[2, 3],
            keepdims=1,
        )
        eps_abs = self.node("Abs", [eps_name], f"{prefix}/eps_abs")
        nu2_plus = self.node("Add", [nu2, eps_abs], f"{prefix}/nu2_plus")
        denom = self.node("Sqrt", [nu2_plus], f"{prefix}/denom")
        normed = self.node("Div", [x, denom], f"{prefix}/normed")
        scaled = self.node("Mul", [normed, w_name], f"{prefix}/scaled")
        return self.node("Add", [scaled, b_name], f"{prefix}/out")

    def tlu(self, x: str, prefix: str, channels: int) -> str:
        tau = self.weights.get(f"{prefix}/tau").reshape(1, channels, 1, 1)
        tau_name = self.add_initializer(f"{prefix}/tau", tau)
        return self.node("Max", [x, tau_name], f"{prefix}/out")

    def conv_block(self, x: str, prefix: str, out_ch: int) -> str:
        x = self.conv2d(x, f"{prefix}/conv", kernel=3)
        x = self.frnorm2d(x, f"{prefix}/frn", out_ch)
        x = self.tlu(x, f"{prefix}/tlu", out_ch)
        return x

    def up_conv_block(self, x: str, prefix: str, out_ch: int) -> str:
        x = self.conv2d_transpose(x, f"{prefix}/conv", kernel=3, stride=2)
        x = self.frnorm2d(x, f"{prefix}/frn", out_ch)
        x = self.tlu(x, f"{prefix}/tlu", out_ch)
        return x

    def blur_pool(self, x: str, prefix: str, channels: int, filt_size: int) -> str:
        kernel, (pad_b, pad_e) = _blurpool_kernel(channels, filt_size)
        k_name = self.add_initializer(f"{prefix}/kernel", kernel)
        # Explicit Pad node so we never depend on asymmetric Conv padding.
        # Pad inputs (opset >= 11): data, pads (int64), constant_value (optional)
        pads_array = [0, 0, pad_b, pad_b, 0, 0, pad_e, pad_e]
        pads_name = self.add_int64_initializer(f"{prefix}/pads", pads_array)
        padded = self.node(
            "Pad",
            [x, pads_name],
            f"{prefix}/padded",
            mode="constant",
        )
        return self.node(
            "Conv",
            [padded, k_name],
            f"{prefix}/blur",
            kernel_shape=[filt_size, filt_size],
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=channels,
        )

    def concat(self, inputs: Sequence[str], output_base: str) -> str:
        return self.node("Concat", inputs, output_base, axis=1)

    def matmul_add(
        self,
        x: str,
        prefix: str,
        weight: np.ndarray,
        bias: np.ndarray,
    ) -> str:
        w_name = self.add_initializer(f"{prefix}/weight", weight)
        b_name = self.add_initializer(f"{prefix}/bias", bias)
        mm = self.node("MatMul", [x, w_name], f"{prefix}/MatMul")
        return self.node("Add", [mm, b_name], f"{prefix}/Add")


# -- Dense weight permutation ---------------------------------------------


def _permute_dense_in(weight: np.ndarray, channels: int, height: int, width: int) -> np.ndarray:
    """Row-permute a Dense weight saved against NHWC flattening so that it
    matches an NCHW flattening of the same (channels, height, width) tensor.
    """
    if weight.shape[0] != channels * height * width:
        raise ValueError(
            f"dense input weight has unexpected shape {weight.shape}, expected "
            f"first dim {channels*height*width}"
        )
    # NHWC flatten ordering: (H, W, C). Reshape to (H, W, C, out) and then
    # transpose to (C, H, W, out) which is the NCHW flatten ordering.
    return weight.reshape(height, width, channels, -1).transpose(2, 0, 1, 3).reshape(
        channels * height * width, -1
    )


def _permute_dense_out(weight: np.ndarray, channels: int, height: int, width: int) -> np.ndarray:
    if weight.shape[1] != channels * height * width:
        raise ValueError(
            f"dense output weight has unexpected shape {weight.shape}, expected "
            f"second dim {channels*height*width}"
        )
    return weight.reshape(-1, height, width, channels).transpose(0, 3, 1, 2).reshape(
        -1, channels * height * width
    )


# -- Top-level builder -----------------------------------------------------


def build_xseg_model(
    weights: Dict[str, np.ndarray],
    *,
    resolution: int = 256,
    base_ch: int = 32,
    in_ch: int = 3,
    out_ch: int = 1,
    batch_size: int = 0,
    opset: int = 13,
    include_logits: bool = False,
    input_name: str = "input",
    output_name: str = "output",
    logits_name: str = "logits",
    model_doc: str = "DeepFaceLab XSeg",
) -> onnx.ModelProto:
    """Construct the ONNX model for XSeg."""

    book = WeightBook(weights)
    g = _Builder(book)

    # ----- encoder -----
    x = input_name
    x = g.conv_block(x, "conv01", base_ch)
    x = x0 = g.conv_block(x, "conv02", base_ch)
    x = g.blur_pool(x, "bp0", base_ch, filt_size=4)

    x = g.conv_block(x, "conv11", base_ch * 2)
    x = x1 = g.conv_block(x, "conv12", base_ch * 2)
    x = g.blur_pool(x, "bp1", base_ch * 2, filt_size=3)

    x = g.conv_block(x, "conv21", base_ch * 4)
    x = x2 = g.conv_block(x, "conv22", base_ch * 4)
    x = g.blur_pool(x, "bp2", base_ch * 4, filt_size=2)

    x = g.conv_block(x, "conv31", base_ch * 8)
    x = g.conv_block(x, "conv32", base_ch * 8)
    x = x3 = g.conv_block(x, "conv33", base_ch * 8)
    x = g.blur_pool(x, "bp3", base_ch * 8, filt_size=2)

    x = g.conv_block(x, "conv41", base_ch * 8)
    x = g.conv_block(x, "conv42", base_ch * 8)
    x = x4 = g.conv_block(x, "conv43", base_ch * 8)
    x = g.blur_pool(x, "bp4", base_ch * 8, filt_size=2)

    x = g.conv_block(x, "conv51", base_ch * 8)
    x = g.conv_block(x, "conv52", base_ch * 8)
    x = x5 = g.conv_block(x, "conv53", base_ch * 8)
    x = g.blur_pool(x, "bp5", base_ch * 8, filt_size=2)

    # ----- bottleneck: flatten -> dense1 -> dense2 -> reshape -----
    bottleneck_ch = base_ch * 8
    bottleneck_hw = 4  # resolution / 2^6
    if resolution // (2 ** 6) != bottleneck_hw:
        raise ValueError(
            f"resolution={resolution} would not bottleneck to {bottleneck_hw}x{bottleneck_hw};"
            " this exporter only supports resolution=256."
        )

    flatten_dim = bottleneck_ch * bottleneck_hw * bottleneck_hw

    flat_shape = g.add_int64_initializer("dense/flat_shape", [-1, flatten_dim])
    x = g.node("Reshape", [x, flat_shape], "dense/flat")

    dense1_w = book.get("dense1/weight")
    dense1_b = book.get("dense1/bias")
    dense1_w = _permute_dense_in(dense1_w, bottleneck_ch, bottleneck_hw, bottleneck_hw)
    x = g.matmul_add(x, "dense1", dense1_w, dense1_b)

    dense2_w = book.get("dense2/weight")
    dense2_b = book.get("dense2/bias")
    dense2_w = _permute_dense_out(dense2_w, bottleneck_ch, bottleneck_hw, bottleneck_hw)
    dense2_b = _permute_dense_out(dense2_b.reshape(1, -1), bottleneck_ch, bottleneck_hw, bottleneck_hw).reshape(-1)
    x = g.matmul_add(x, "dense2", dense2_w, dense2_b)

    nchw_shape = g.add_int64_initializer(
        "dense/nchw_shape",
        [-1, bottleneck_ch, bottleneck_hw, bottleneck_hw],
    )
    x = g.node("Reshape", [x, nchw_shape], "dense/reshape")

    # ----- decoder -----
    x = g.up_conv_block(x, "up5", base_ch * 4)
    x = g.concat([x, x5], "up5/concat")
    x = g.conv_block(x, "uconv53", base_ch * 8)
    x = g.conv_block(x, "uconv52", base_ch * 8)
    x = g.conv_block(x, "uconv51", base_ch * 8)

    x = g.up_conv_block(x, "up4", base_ch * 4)
    x = g.concat([x, x4], "up4/concat")
    x = g.conv_block(x, "uconv43", base_ch * 8)
    x = g.conv_block(x, "uconv42", base_ch * 8)
    x = g.conv_block(x, "uconv41", base_ch * 8)

    x = g.up_conv_block(x, "up3", base_ch * 4)
    x = g.concat([x, x3], "up3/concat")
    x = g.conv_block(x, "uconv33", base_ch * 8)
    x = g.conv_block(x, "uconv32", base_ch * 8)
    x = g.conv_block(x, "uconv31", base_ch * 8)

    x = g.up_conv_block(x, "up2", base_ch * 4)
    x = g.concat([x, x2], "up2/concat")
    x = g.conv_block(x, "uconv22", base_ch * 4)
    x = g.conv_block(x, "uconv21", base_ch * 4)

    x = g.up_conv_block(x, "up1", base_ch * 2)
    x = g.concat([x, x1], "up1/concat")
    x = g.conv_block(x, "uconv12", base_ch * 2)
    x = g.conv_block(x, "uconv11", base_ch * 2)

    x = g.up_conv_block(x, "up0", base_ch)
    x = g.concat([x, x0], "up0/concat")
    x = g.conv_block(x, "uconv02", base_ch)
    x = g.conv_block(x, "uconv01", base_ch)

    # ----- output -----
    logits = g.conv2d(x, "out_conv", kernel=3)
    if include_logits:
        g.nodes.append(
            helper.make_node(
                "Identity",
                inputs=[logits],
                outputs=[logits_name],
                name=f"{logits_name}/Identity",
            )
        )
    g.nodes.append(
        helper.make_node(
            "Sigmoid",
            inputs=[logits],
            outputs=[output_name],
            name=f"{output_name}/Sigmoid",
        )
    )

    # ----- assemble graph -----
    batch_dim = batch_size if batch_size > 0 else "N"
    input_info = helper.make_tensor_value_info(
        input_name,
        TensorProto.FLOAT,
        [batch_dim, in_ch, resolution, resolution],
    )
    output_info = helper.make_tensor_value_info(
        output_name,
        TensorProto.FLOAT,
        [batch_dim, out_ch, resolution, resolution],
    )
    outputs = [output_info]
    if include_logits:
        outputs.append(
            helper.make_tensor_value_info(
                logits_name,
                TensorProto.FLOAT,
                [batch_dim, out_ch, resolution, resolution],
            )
        )

    graph = helper.make_graph(
        nodes=g.nodes,
        name="XSeg",
        inputs=[input_info],
        outputs=outputs,
        initializer=g.inits,
        doc_string=model_doc,
    )

    opset_imports = [helper.make_opsetid("", opset)]
    model = helper.make_model(
        graph,
        opset_imports=opset_imports,
        producer_name="DeepFaceLab.tools.export_xseg_onnx",
    )
    model.ir_version = 7  # broad ORT compatibility
    return model


def load_weights_npy(path: Path) -> Dict[str, np.ndarray]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"unexpected content in {path!s}: expected a dict, got {type(data).__name__}"
        )
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export DeepFaceLab XSeg .npy weights to an ONNX model that runs "
            "on onnxruntime CUDA EP without falling back to CPU."
        )
    )
    parser.add_argument("input", type=Path, help="Path to the XSeg_<res>.npy weight file.")
    parser.add_argument("output", type=Path, help="Path to write the .onnx model to.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=256,
        help="Input/output spatial size in pixels (default: 256).",
    )
    parser.add_argument(
        "--base-ch",
        type=int,
        default=32,
        help="XSeg base channel count (default: 32, matches DFL).",
    )
    parser.add_argument("--in-ch", type=int, default=3, help="Number of input channels (default: 3).")
    parser.add_argument("--out-ch", type=int, default=1, help="Number of output channels (default: 1).")
    parser.add_argument(
        "--batch",
        type=int,
        default=0,
        help="Fix the batch dimension. 0 (default) leaves it dynamic.",
    )
    parser.add_argument("--opset", type=int, default=13, help="Target ONNX opset (default: 13).")
    parser.add_argument(
        "--input-name", default="input", help="Name of the graph input tensor (default: 'input')."
    )
    parser.add_argument(
        "--output-name", default="output", help="Name of the graph output tensor (default: 'output')."
    )
    parser.add_argument(
        "--include-logits",
        action="store_true",
        help="Expose the pre-sigmoid logits as a second output.",
    )
    parser.add_argument(
        "--no-fix-pads",
        action="store_true",
        help="Skip the post-export ConvTranspose pad symmetrisation pass.",
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="Skip onnx.checker validation (useful for partial debugging).",
    )
    args = parser.parse_args(argv)

    weights = load_weights_npy(args.input)
    model = build_xseg_model(
        weights,
        resolution=args.resolution,
        base_ch=args.base_ch,
        in_ch=args.in_ch,
        out_ch=args.out_ch,
        batch_size=args.batch,
        opset=args.opset,
        include_logits=args.include_logits,
        input_name=args.input_name,
        output_name=args.output_name,
    )

    if not args.no_fix_pads:
        fixed = fix_convtranspose_asymmetric_pads(model)
        if fixed:
            print(f"Rewrote {fixed} ConvTranspose node(s) to symmetric padding.")

    if not args.no_check:
        onnx.checker.check_model(model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
