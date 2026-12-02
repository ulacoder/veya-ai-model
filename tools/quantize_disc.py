"""Quantise the optic-disc ONNX models from notebook 06a to int8 for the 512 MB Render instance.

    python tools/quantize_disc.py <dir with disc_seg.onnx and glaucoma_disc_cls.onnx> model_bundle/ensemble

Classifier weights shrink 4x (80 MB -> 20 MB); the segmentation net stays fp32. Measured on the full server with
the real 06a v2 weights: fp32 seg + int8 classifier +38 MB peak RSS (all-fp32: +97 MB), about +0.5 s per image. Accuracy after quantisation must be checked against the
fp32 model on real images (notebook 06e) before the "disc" block is added to ensemble.json.
"""
import os
import sys

from onnxruntime.quantization import QuantType, quantize_dynamic

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
# Only the classifier is quantised. Dynamic int8 Conv quantisation breaks the segmentation net (on 40 real photos
# the disc was found in 4/40 instead of 39/40), so disc_seg.onnx is copied in fp32 (14.6 MB).
import shutil
shutil.copy(os.path.join(src, "disc_seg.onnx"), os.path.join(dst, "disc_seg.onnx"))
print("disc_seg kept in fp32")
for name in ("glaucoma_disc_cls",):
    quantize_dynamic(os.path.join(src, f"{name}.onnx"), os.path.join(dst, f"{name}.onnx"),
                     weight_type=QuantType.QUInt8, op_types_to_quantize=["Conv", "MatMul", "Gemm"])
    print(name, os.path.getsize(os.path.join(src, f"{name}.onnx")) // 2**20, "MB ->",
          os.path.getsize(os.path.join(dst, f"{name}.onnx")) // 2**20, "MB")
