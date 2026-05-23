"""Smoke tests for the ONNX exporter and the ConvTranspose pad fix pass.

The tests generate random weights with the same shapes the DeepFaceLab
XSeg model would save, push them through ``build_xseg_model``, and then
exercise ``fix_convtranspose_asymmetric_pads`` on a hand-built bad graph
that mimics what ``tf2onnx`` would emit.

Run as a module: ``python -m tools.test_export_xseg_onnx``
or directly: ``python tools/test_export_xseg_onnx.py``.

``onnx.checker.check_model`` is skipped by default because the onnx C++
extension can crash on some Windows + Python combinations -- which Python
cannot catch. Set ``DFL_SMOKE_TEST_RUN_CHECKER=1`` to enable it.
"""

from __future__ import annotations

import io
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.export_xseg_onnx import build_xseg_model
from tools.fix_convtranspose_pads import fix_convtranspose_asymmetric_pads


import os

_RUN_CHECKER = os.environ.get("DFL_SMOKE_TEST_RUN_CHECKER") == "1"


def _safe_check(model: onnx.ModelProto) -> None:
    """Optionally run onnx.checker.check_model.

    The onnx C++ extension can crash (segfault) on some Windows + Python
    combinations -- that cannot be caught from Python -- so we keep the
    checker call gated behind an opt-in environment variable. Structural
    checks in the smoke tests are sufficient to catch the failure modes we
    care about.
    """
    if not _RUN_CHECKER:
        return
    onnx.checker.check_model(model)


def fake_xseg_weights(base_ch: int = 32, in_ch: int = 3, out_ch: int = 1) -> dict:
    rng = np.random.default_rng(0)
    d: dict = {}

    def conv(prefix: str, in_c: int, out_c: int, k: int = 3) -> None:
        # TF Conv2D weight layout: (kH, kW, in, out)
        d[f"{prefix}/conv/weight:0"] = rng.standard_normal((k, k, in_c, out_c)).astype(np.float32)
        d[f"{prefix}/conv/bias:0"] = rng.standard_normal((out_c,)).astype(np.float32)
        d[f"{prefix}/frn/weight:0"] = rng.standard_normal((out_c,)).astype(np.float32)
        d[f"{prefix}/frn/bias:0"] = rng.standard_normal((out_c,)).astype(np.float32)
        d[f"{prefix}/frn/eps:0"] = rng.standard_normal((1,)).astype(np.float32)
        d[f"{prefix}/tlu/tau:0"] = rng.standard_normal((out_c,)).astype(np.float32)

    def upconv(prefix: str, in_c: int, out_c: int, k: int = 3) -> None:
        # TF Conv2DTranspose weight layout: (kH, kW, out, in)
        d[f"{prefix}/conv/weight:0"] = rng.standard_normal((k, k, out_c, in_c)).astype(np.float32)
        d[f"{prefix}/conv/bias:0"] = rng.standard_normal((out_c,)).astype(np.float32)
        d[f"{prefix}/frn/weight:0"] = rng.standard_normal((out_c,)).astype(np.float32)
        d[f"{prefix}/frn/bias:0"] = rng.standard_normal((out_c,)).astype(np.float32)
        d[f"{prefix}/frn/eps:0"] = rng.standard_normal((1,)).astype(np.float32)
        d[f"{prefix}/tlu/tau:0"] = rng.standard_normal((out_c,)).astype(np.float32)

    # encoder
    conv("conv01", in_ch, base_ch)
    conv("conv02", base_ch, base_ch)
    conv("conv11", base_ch, base_ch * 2)
    conv("conv12", base_ch * 2, base_ch * 2)
    conv("conv21", base_ch * 2, base_ch * 4)
    conv("conv22", base_ch * 4, base_ch * 4)
    conv("conv31", base_ch * 4, base_ch * 8)
    conv("conv32", base_ch * 8, base_ch * 8)
    conv("conv33", base_ch * 8, base_ch * 8)
    for name in ("conv41", "conv42", "conv43", "conv51", "conv52", "conv53"):
        conv(name, base_ch * 8, base_ch * 8)

    # bottleneck
    d["dense1/weight:0"] = rng.standard_normal((base_ch * 8 * 4 * 4, 512)).astype(np.float32)
    d["dense1/bias:0"] = rng.standard_normal((512,)).astype(np.float32)
    d["dense2/weight:0"] = rng.standard_normal((512, base_ch * 8 * 4 * 4)).astype(np.float32)
    d["dense2/bias:0"] = rng.standard_normal((base_ch * 8 * 4 * 4,)).astype(np.float32)

    # decoder
    upconv("up5", base_ch * 8, base_ch * 4)
    conv("uconv53", base_ch * 12, base_ch * 8)
    conv("uconv52", base_ch * 8, base_ch * 8)
    conv("uconv51", base_ch * 8, base_ch * 8)
    upconv("up4", base_ch * 8, base_ch * 4)
    conv("uconv43", base_ch * 12, base_ch * 8)
    conv("uconv42", base_ch * 8, base_ch * 8)
    conv("uconv41", base_ch * 8, base_ch * 8)
    upconv("up3", base_ch * 8, base_ch * 4)
    conv("uconv33", base_ch * 12, base_ch * 8)
    conv("uconv32", base_ch * 8, base_ch * 8)
    conv("uconv31", base_ch * 8, base_ch * 8)
    upconv("up2", base_ch * 8, base_ch * 4)
    conv("uconv22", base_ch * 8, base_ch * 4)
    conv("uconv21", base_ch * 4, base_ch * 4)
    upconv("up1", base_ch * 4, base_ch * 2)
    conv("uconv12", base_ch * 4, base_ch * 2)
    conv("uconv11", base_ch * 2, base_ch * 2)
    upconv("up0", base_ch * 2, base_ch)
    conv("uconv02", base_ch * 2, base_ch)
    conv("uconv01", base_ch, base_ch)

    # final 1x1 conv
    d["out_conv/weight:0"] = rng.standard_normal((3, 3, base_ch, out_ch)).astype(np.float32)
    d["out_conv/bias:0"] = rng.standard_normal((out_ch,)).astype(np.float32)
    return d


def test_export_full() -> None:
    weights = fake_xseg_weights()
    model = build_xseg_model(weights, resolution=256, base_ch=32, batch_size=1)
    _safe_check(model)

    # No ConvTranspose should have asymmetric pads in our exported graph.
    convt_count = 0
    for node in model.graph.node:
        if node.op_type != "ConvTranspose":
            continue
        convt_count += 1
        pads = None
        for a in node.attribute:
            if a.name == "pads":
                pads = list(a.ints)
        assert pads is not None, f"ConvTranspose {node.name!r} missing 'pads'"
        n = len(pads) // 2
        assert pads[:n] == pads[n:], f"asymmetric pads {pads} on {node.name!r}"
    # XSeg has six up-conv blocks (up0..up5)
    assert convt_count == 6, f"expected 6 ConvTranspose nodes, got {convt_count}"

    # Output shape declared on the graph output
    out_shape = [d.dim_value if d.HasField("dim_value") else d.dim_param
                 for d in model.graph.output[0].type.tensor_type.shape.dim]
    assert out_shape == [1, 1, 256, 256], f"unexpected output shape {out_shape}"
    print(f"PASS test_export_full ({len(model.graph.node)} nodes, {convt_count} ConvTranspose)")


def _build_bad_convtranspose() -> onnx.ModelProto:
    # 1x1x4x4 input, ConvTranspose with asymmetric pads [0,0,1,1] (begin),
    # output_padding=0, kernel=3, stride=2. This is the pattern tf2onnx
    # produces for TF 'SAME' deconv.
    n_in = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4])
    n_out = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 8, 8])
    w = numpy_helper.from_array(np.ones((1, 1, 3, 3), dtype=np.float32), name="W")
    node = helper.make_node(
        "ConvTranspose",
        inputs=["X", "W"],
        outputs=["Y"],
        name="bad_deconv",
        kernel_shape=[3, 3],
        strides=[2, 2],
        pads=[0, 0, 1, 1],  # asymmetric (begin=[0,0], end=[1,1])
        dilations=[1, 1],
    )
    graph = helper.make_graph(
        [node],
        "bad",
        inputs=[n_in],
        outputs=[n_out],
        initializer=[w],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    return model


def test_fix_pads_explicit_asymmetric() -> None:
    model = _build_bad_convtranspose()
    n = fix_convtranspose_asymmetric_pads(model)
    assert n == 1, f"expected 1 rewrite, got {n}"
    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["ConvTranspose", "Slice"], op_types
    ct = model.graph.node[0]
    pads = [list(a.ints) for a in ct.attribute if a.name == "pads"][0]
    assert pads == [0, 0, 0, 0], pads
    _safe_check(model)
    print("PASS test_fix_pads_explicit_asymmetric")


def test_fix_pads_same_upper() -> None:
    model = _build_bad_convtranspose()
    # remove the explicit pads and use auto_pad=SAME_UPPER
    ct = model.graph.node[0]
    del ct.attribute[:]
    ct.attribute.extend(
        [
            helper.make_attribute("kernel_shape", [3, 3]),
            helper.make_attribute("strides", [2, 2]),
            helper.make_attribute("dilations", [1, 1]),
            helper.make_attribute("auto_pad", "SAME_UPPER"),
        ]
    )
    n = fix_convtranspose_asymmetric_pads(model)
    assert n == 1, f"expected 1 rewrite, got {n}"
    op_types = [node.op_type for node in model.graph.node]
    assert op_types == ["ConvTranspose", "Slice"], op_types
    pads = [list(a.ints) for a in model.graph.node[0].attribute if a.name == "pads"][0]
    assert pads == [0, 0, 0, 0], pads
    auto_pad = [a.s.decode() for a in model.graph.node[0].attribute if a.name == "auto_pad"]
    assert auto_pad == ["NOTSET"], auto_pad
    _safe_check(model)
    print("PASS test_fix_pads_same_upper")


def _reference_convtranspose_2d(
    x: np.ndarray,
    w: np.ndarray,
    stride: int,
    pads: list,
    output_padding: int = 0,
) -> np.ndarray:
    """Minimal NCHW ConvTranspose with explicit pads. NumPy reference."""
    n, c_in, h_in, w_in = x.shape
    c_in_w, c_out, kh, kw = w.shape
    assert c_in == c_in_w
    pb_h, pb_w, pe_h, pe_w = pads
    full_h = stride * (h_in - 1) + output_padding + kh
    full_w = stride * (w_in - 1) + output_padding + kw
    out_full = np.zeros((n, c_out, full_h, full_w), dtype=np.float32)
    for b in range(n):
        for ci in range(c_in):
            for hi in range(h_in):
                for wi in range(w_in):
                    val = x[b, ci, hi, wi]
                    out_full[
                        b, :, hi * stride : hi * stride + kh, wi * stride : wi * stride + kw
                    ] += val * w[ci, :, :, :]
    return out_full[:, :, pb_h : full_h - pe_h, pb_w : full_w - pe_w]


def test_fix_pads_numerical_equivalence() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal((1, 2, 5, 5)).astype(np.float32)
    w = rng.standard_normal((2, 3, 3, 3)).astype(np.float32)

    original_pads = [0, 0, 1, 1]  # asymmetric like tf2onnx emits
    ref = _reference_convtranspose_2d(x, w, stride=2, pads=original_pads)

    sym_pads = [0, 0, 0, 0]
    full = _reference_convtranspose_2d(x, w, stride=2, pads=sym_pads)
    # apply Slice as the fix pass would (start=delta_begin, end=-delta_end or INT_MAX)
    rewritten = full[:, :, 0 : full.shape[2] - 1, 0 : full.shape[3] - 1]

    np.testing.assert_allclose(ref, rewritten, atol=0.0, rtol=0.0)
    print("PASS test_fix_pads_numerical_equivalence")


def test_fix_pads_symmetric_noop() -> None:
    model = _build_bad_convtranspose()
    # rewrite the node to have symmetric pads -> should be a no-op
    ct = model.graph.node[0]
    for a in ct.attribute:
        if a.name == "pads":
            del a.ints[:]
            a.ints.extend([1, 1, 1, 1])
    ct.attribute.append(helper.make_attribute("output_padding", [1, 1]))
    n = fix_convtranspose_asymmetric_pads(model)
    assert n == 0, f"expected 0 rewrites for symmetric input, got {n}"
    assert [node.op_type for node in model.graph.node] == ["ConvTranspose"]
    print("PASS test_fix_pads_symmetric_noop")


def test_pickle_roundtrip() -> None:
    weights = fake_xseg_weights()
    buf = io.BytesIO()
    pickle.dump(weights, buf, 4)
    buf.seek(0)
    reloaded = pickle.load(buf)
    model = build_xseg_model(reloaded, resolution=256, base_ch=32, batch_size=2)
    _safe_check(model)
    print("PASS test_pickle_roundtrip")


def test_cli_end_to_end(tmpdir: Path) -> None:
    npy_path = tmpdir / "XSeg_256.npy"
    onnx_path = tmpdir / "XSeg_256.onnx"
    weights = fake_xseg_weights()
    with open(npy_path, "wb") as f:
        pickle.dump(weights, f, 4)
    from tools.export_xseg_onnx import main as export_main
    rc = export_main([str(npy_path), str(onnx_path), "--batch", "1", "--no-check"])
    assert rc == 0
    assert onnx_path.exists()
    m = onnx.load(str(onnx_path))
    _safe_check(m)
    print(f"PASS test_cli_end_to_end ({onnx_path.stat().st_size} bytes)")


def main() -> int:
    test_fix_pads_explicit_asymmetric()
    test_fix_pads_same_upper()
    test_fix_pads_symmetric_noop()
    test_fix_pads_numerical_equivalence()
    test_export_full()
    test_pickle_roundtrip()
    with tempfile.TemporaryDirectory() as tmp:
        test_cli_end_to_end(Path(tmp))
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
