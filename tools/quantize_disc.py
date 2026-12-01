"""Quantise the optic-disc ONNX models from notebook 06a to int8 for the 512 MB Render instance.

    python tools/quantize_disc.py <dir with disc_seg.onnx and glaucoma_disc_cls.onnx> model_bundle/ensemble

Weights shrink about 4x (14 MB -> 3 MB, 80 MB -> 20 MB). Measured on the full server (3 models + disc, int8):
+41 MB peak RSS and +0.6 s per image with 1 thread. Accuracy after quantisation must be checked against the
fp32 model on real images (notebook 06e) before the "disc" block is added to ensemble.json.
"""
import os
import sys

from onnxruntime.quantization import QuantType, quantize_dynamic

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for name in ("disc_seg", "glaucoma_disc_cls"):
    quantize_dynamic(os.path.join(src, f"{name}.onnx"), os.path.join(dst, f"{name}.onnx"),
                     weight_type=QuantType.QUInt8, op_types_to_quantize=["Conv", "MatMul", "Gemm"])
    print(name, os.path.getsize(os.path.join(src, f"{name}.onnx")) // 2**20, "MB ->",
          os.path.getsize(os.path.join(dst, f"{name}.onnx")) // 2**20, "MB")
