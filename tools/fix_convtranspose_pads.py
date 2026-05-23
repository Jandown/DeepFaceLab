"""Rewrite ConvTranspose nodes with asymmetric padding into a symmetric
ConvTranspose plus a trailing Slice.

The onnxruntime CUDA execution provider does not support ConvTranspose with
asymmetric pads or with `auto_pad` set to SAME_UPPER / SAME_LOWER (cuDNN's
ConvTranspose kernel only accepts symmetric padding). When such a node is
present in the graph, the provider transparently falls back to the CPU EP,
which kills GPU throughput for the whole sub-graph that crosses the boundary.

The transformation here is a numerically lossless rewrite:

    ConvTranspose(pads=[pb_h, pb_w, pe_h, pe_w])
    becomes
    ConvTranspose(pads=[m_h, m_w, m_h, m_w]) -> Slice(starts, ends, axes)

where ``m = min(pb, pe)`` along each spatial axis. The Slice node then removes
the extra ``pb - m`` from the beginning and ``pe - m`` from the end of the
ConvTranspose output. ``auto_pad`` set to SAME_UPPER / SAME_LOWER is first
resolved to the concrete asymmetric pads it would produce, then rewritten.

This is usable as a library (``fix_convtranspose_asymmetric_pads(model)``) or
as a CLI (``python -m tools.fix_convtranspose_pads input.onnx output.onnx``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import onnx
from onnx import AttributeProto, NodeProto, TensorProto, helper, numpy_helper


_INT64_MAX = (1 << 63) - 1


def _attr_ints(node: NodeProto, name: str) -> Optional[List[int]]:
    for a in node.attribute:
        if a.name == name:
            return list(a.ints)
    return None


def _attr_str(node: NodeProto, name: str) -> Optional[str]:
    for a in node.attribute:
        if a.name == name:
            return a.s.decode() if isinstance(a.s, bytes) else a.s
    return None


def _resolve_same_pads(
    kernel_shape: Sequence[int],
    strides: Sequence[int],
    dilations: Sequence[int],
    output_padding: Sequence[int],
    auto_pad: str,
) -> Tuple[List[int], List[int]]:
    """Compute concrete pads_begin / pads_end for ConvTranspose with SAME_*.

    Uses the ONNX spec formula with ``output_shape[i] = input_shape[i] *
    strides[i]``. The input shape cancels out so this works without shape
    inference.
    """
    n = len(kernel_shape)
    pads_begin = [0] * n
    pads_end = [0] * n
    for i in range(n):
        total = (
            output_padding[i]
            + (kernel_shape[i] - 1) * dilations[i]
            + 1
            - strides[i]
        )
        if total < 0:
            total = 0
        half = total // 2
        if auto_pad == "SAME_UPPER":
            pads_begin[i] = half
            pads_end[i] = total - half
        else:  # SAME_LOWER
            pads_end[i] = half
            pads_begin[i] = total - half
    return pads_begin, pads_end


def _unique_name(used: set, base: str) -> str:
    name = base
    i = 0
    while name in used:
        i += 1
        name = f"{base}_{i}"
    used.add(name)
    return name


def fix_convtranspose_asymmetric_pads(model: onnx.ModelProto) -> int:
    """Rewrite every ConvTranspose with asymmetric pads in ``model.graph``.

    Returns the number of nodes that were rewritten. The model is mutated in
    place; pass a copy if you need to keep the original.
    """
    graph = model.graph

    used_names: set = set()
    for n in graph.node:
        if n.name:
            used_names.add(n.name)
    for t in list(graph.initializer) + list(graph.input) + list(graph.output) + list(graph.value_info):
        used_names.add(t.name)

    new_nodes: List[NodeProto] = []
    rewritten = 0

    for node in graph.node:
        if node.op_type != "ConvTranspose":
            new_nodes.append(node)
            continue

        kernel_shape = _attr_ints(node, "kernel_shape")
        strides = _attr_ints(node, "strides")
        dilations = _attr_ints(node, "dilations")
        output_padding = _attr_ints(node, "output_padding")
        pads = _attr_ints(node, "pads")
        auto_pad = _attr_str(node, "auto_pad") or "NOTSET"

        # If the user asked for SAME_UPPER/LOWER, resolve to concrete pads so
        # we can perform the symmetrisation rewrite. VALID and NOTSET we leave
        # alone if pads are already symmetric (or absent).
        if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
            if kernel_shape is None or strides is None:
                # Not enough info to resolve; leave the node as-is and let the
                # caller deal with it. CUDA EP will likely still fall back.
                new_nodes.append(node)
                continue
            n_spatial = len(kernel_shape)
            if dilations is None:
                dilations = [1] * n_spatial
            if output_padding is None:
                output_padding = [0] * n_spatial
            pads_begin, pads_end = _resolve_same_pads(
                kernel_shape, strides, dilations, output_padding, auto_pad
            )
            auto_pad = "NOTSET"
        elif pads is None or len(pads) == 0:
            # VALID or implicit zero pads -- already symmetric (all zero).
            new_nodes.append(node)
            continue
        else:
            n_spatial = len(pads) // 2
            pads_begin = list(pads[:n_spatial])
            pads_end = list(pads[n_spatial:])

        # Already symmetric? Nothing to do (still strip SAME_* in favour of
        # explicit NOTSET pads so downstream tools have an easier time, but
        # only if we actually had to resolve them).
        if all(b == e for b, e in zip(pads_begin, pads_end)) and auto_pad == "NOTSET":
            if _attr_str(node, "auto_pad") in ("SAME_UPPER", "SAME_LOWER"):
                # we just resolved a SAME_* to symmetric pads -- update the
                # node in place so the CUDA EP no longer sees auto_pad.
                _replace_attrs(
                    node,
                    pads=pads_begin + pads_end,
                    auto_pad="NOTSET",
                )
                rewritten += 1
            new_nodes.append(node)
            continue

        # Asymmetric -- rewrite as symmetric ConvTranspose + Slice.
        sym_pad = [min(b, e) for b, e in zip(pads_begin, pads_end)]
        delta_begin = [b - m for b, m in zip(pads_begin, sym_pad)]
        delta_end = [e - m for e, m in zip(pads_end, sym_pad)]

        original_output = node.output[0]
        intermediate_name = _unique_name(used_names, original_output + "_sym")

        new_conv = NodeProto()
        new_conv.CopyFrom(node)
        new_conv.output[0] = intermediate_name
        _replace_attrs(
            new_conv,
            pads=sym_pad + sym_pad,
            auto_pad="NOTSET",
        )
        new_nodes.append(new_conv)

        # Slice input tensors -- emit them as initializers so the node has no
        # runtime dependency.
        n_spatial = len(sym_pad)
        starts: List[int] = []
        ends: List[int] = []
        axes: List[int] = []
        for i in range(n_spatial):
            if delta_begin[i] == 0 and delta_end[i] == 0:
                continue
            starts.append(delta_begin[i])
            ends.append(_INT64_MAX if delta_end[i] == 0 else -delta_end[i])
            axes.append(2 + i)

        starts_name = _unique_name(used_names, original_output + "_slice_starts")
        ends_name = _unique_name(used_names, original_output + "_slice_ends")
        axes_name = _unique_name(used_names, original_output + "_slice_axes")
        graph.initializer.extend(
            [
                _i64_initializer(starts_name, starts),
                _i64_initializer(ends_name, ends),
                _i64_initializer(axes_name, axes),
            ]
        )

        slice_node = helper.make_node(
            "Slice",
            inputs=[intermediate_name, starts_name, ends_name, axes_name],
            outputs=[original_output],
            name=_unique_name(used_names, original_output + "_slice"),
        )
        new_nodes.append(slice_node)
        rewritten += 1

    if rewritten:
        del graph.node[:]
        graph.node.extend(new_nodes)

    return rewritten


def _i64_initializer(name: str, values: Sequence[int]) -> TensorProto:
    return helper.make_tensor(
        name=name,
        data_type=TensorProto.INT64,
        dims=[len(values)],
        vals=list(values),
    )


def _replace_attrs(node: NodeProto, **updates) -> None:
    """Replace named attributes on ``node``. Pass ``None`` to drop one."""
    keep = [a for a in node.attribute if a.name not in updates]
    del node.attribute[:]
    node.attribute.extend(keep)
    for name, value in updates.items():
        if value is None:
            continue
        if isinstance(value, str):
            node.attribute.append(helper.make_attribute(name, value))
        elif isinstance(value, (list, tuple)):
            node.attribute.append(helper.make_attribute(name, list(value)))
        elif isinstance(value, int):
            node.attribute.append(helper.make_attribute(name, value))
        else:
            raise TypeError(f"Unsupported attribute value type for {name}: {type(value)!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite ConvTranspose nodes with asymmetric padding (or "
            "auto_pad=SAME_*) into symmetric ConvTranspose + Slice so that "
            "the onnxruntime CUDA execution provider stops falling back to "
            "CPU."
        )
    )
    parser.add_argument("input", type=Path, help="Path to the input .onnx file.")
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="Output path. Defaults to overwriting the input file.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run onnx.checker on the rewritten model before saving.",
    )
    args = parser.parse_args(argv)

    model = onnx.load(str(args.input))
    n_changed = fix_convtranspose_asymmetric_pads(model)
    print(f"Rewrote {n_changed} ConvTranspose node(s).")

    if args.check:
        onnx.checker.check_model(model)

    out_path = args.output if args.output is not None else args.input
    onnx.save(model, str(out_path))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
