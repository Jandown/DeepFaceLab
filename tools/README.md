# DeepFaceLab → ONNX tools

These are small standalone utilities for exporting / repairing ONNX models that
ship with this repository. They do **not** depend on TensorFlow; only `numpy`
and `onnx` are required.

```bash
pip install onnx numpy
# optional, only needed if you want to verify the exported graph on GPU:
pip install onnxruntime-gpu
```

## `export_xseg_onnx.py` — convert XSeg `.npy` weights to ONNX

DeepFaceLab stores XSeg weights as pickled NumPy dicts (`XSeg_<resolution>.npy`).
This script rebuilds the XSeg U-Net described in
[`core/leras/models/XSeg.py`](../core/leras/models/XSeg.py) as an ONNX graph
and writes the weights straight from the `.npy` file into it.

The generated graph:

* uses the **NCHW** layout (the ONNX convention);
* emits **symmetric padding** for every `ConvTranspose` node, so the model
  runs on `onnxruntime` CUDAExecutionProvider without falling back to CPU;
* emits a single output `output` (the `sigmoid`-activated mask in `[0, 1]`).
  Pass `--include-logits` to expose the pre-sigmoid `logits` as well.

```bash
# typical use (run from the repository root)
python tools/export_xseg_onnx.py XSeg_256.npy XSeg_256.onnx

# pin the batch dimension and target opset
python tools/export_xseg_onnx.py XSeg_256.npy XSeg_256.onnx \
    --batch 1 --opset 13

# equivalent module form, if your Python install adds the current directory
# to sys.path (regular CPython does; some "embedded" / portable installs do
# not):
python -m tools.export_xseg_onnx XSeg_256.npy XSeg_256.onnx
```

Verify with `onnxruntime`:

```python
import numpy as np
import onnxruntime as ort

sess = ort.InferenceSession(
    "XSeg_256.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)
inp = np.random.rand(1, 3, 256, 256).astype(np.float32)
(mask,) = sess.run(None, {"input": inp})
print(mask.shape)  # (1, 1, 256, 256)
```

### Why a custom exporter instead of `tf2onnx`?

`tf2onnx` works for forward inference but, with `padding='SAME'` on
`Conv2DTranspose`, it emits ONNX `ConvTranspose` nodes with **asymmetric**
`pads` (e.g. `[0, 0, 1, 1]`). cuDNN does not support asymmetric padding for
deconvolution, so onnxruntime silently falls back to the CPU EP for those
nodes – which kills GPU throughput across the decoder. The exporter here
sidesteps the problem entirely by emitting the mathematically equivalent
symmetric form (`pads=[1,1,1,1]`, `output_padding=[1,1]` for `k=3, s=2`).

## `fix_convtranspose_pads.py` — repair an existing ONNX file

If you already have an ONNX file produced by `tf2onnx`, PyTorch, or another
tool and `ConvTranspose` is running on CPU, you can rewrite the graph in
place:

```bash
python tools/fix_convtranspose_pads.py broken.onnx fixed.onnx
# or rewrite in place
python tools/fix_convtranspose_pads.py model.onnx
```

The rewrite is numerically lossless. For each `ConvTranspose` whose `pads`
are asymmetric (or whose `auto_pad` is `SAME_UPPER` / `SAME_LOWER`), the
script:

1. computes the minimum symmetric `pads` along each spatial axis;
2. replaces the original node with a `ConvTranspose` using those symmetric
   `pads`;
3. inserts a `Slice` node that removes the surplus `pad_begin - min` from
   the start and `pad_end - min` from the end of every spatial axis.

This guarantees that the post-rewrite output is bit-for-bit identical to the
original while keeping cuDNN happy.

Use the standalone tool as a library too:

```python
import onnx
from tools.fix_convtranspose_pads import fix_convtranspose_asymmetric_pads

model = onnx.load("broken.onnx")
n_changed = fix_convtranspose_asymmetric_pads(model)  # mutates in place
print(f"rewrote {n_changed} ConvTranspose node(s)")
onnx.save(model, "fixed.onnx")
```

## Running the smoke tests

```bash
python tools/test_export_xseg_onnx.py
```

The tests fabricate XSeg weights with the same shapes the real model would
save, build the ONNX graph, and verify:

* every `ConvTranspose` in the exported graph has symmetric `pads`;
* the graph has the expected number of nodes / outputs;
* `fix_convtranspose_asymmetric_pads` rewrites both explicit asymmetric
  pads and `auto_pad=SAME_*` into symmetric ConvTranspose + Slice;
* the rewrite is numerically bit-exact against a NumPy reference.

Set `DFL_SMOKE_TEST_RUN_CHECKER=1` to additionally run
`onnx.checker.check_model`; it is skipped by default because the onnx C++
extension can crash on certain Windows + Python combinations in a way
Python cannot catch.
