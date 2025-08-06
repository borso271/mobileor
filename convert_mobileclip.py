"""
Create environment

install dependencies:
pip install torch==2.2.2 open_clip_torch
pip install ai-edge-torch

Convert MobileCLIP-B to an INT-8 .tflite

When you quantise a model ( e.g. from FP32 → INT8 ) you nearly always lose a fraction of a percent of accuracy.
If you care about that drop, you can measure it:

Role	Tool you run on the desktop	Why
Reference (“ground-truth”) model	PyTorch or ONNX Runtime running the original FP32/FP16 weights	Gives you the logits/probabilities that your training code produced.
Quantised mobile model	TensorFlow-Lite runtime (or LiteRT) running the exported .tflite flat-buffer	Shows what you’ll get on the phone after INT8 / 4-bit rounding.

"""

import torch, open_clip, ai_edge_torch as aet
from mobileclip.modules.common.mobileone import reparameterize_model

# 1 ▸ load & prep the PyTorch weights
model, _, _ = open_clip.create_model_and_transforms(
        "MobileCLIP-B", pretrained="datacompdr")
image_enc = reparameterize_model(model.image_encoder).eval()

# 2 ▸ choose an INT8 recipe (per-channel, dynamic scales)
quant_cfg  = aet.quant_recipes.full_int8_dynamic_recipe()

# 3 ▸ convert and quantise in one call
edge_model = aet.convert(image_enc,
                         sample_inputs=(torch.randn(1,3,224,224),),
                         quant_config=quant_cfg)

edge_model.export("mobileclip_b_int8.tflite")   # ≈ 95 MB instead of 600 MB
