"""Unlimited-SVG loading and NPU unit wrappers (FHA port)."""
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

import os
M = os.environ.get("UNLIMITED_SVG_DIR", "Unlimited-SVG")  # local snapshot of baidu/Unlimited-SVG@b639846504cd82058351bd2db65da17c4a848b6c


def load():
    tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
    w = next(Path(M).glob("model*.safetensors"))
    with safe_open(w, framework="pt", device="cpu") as f:
        meta = f.metadata()
    # the shipped shard has no format metadata, so the standard loader fails: pass the state dict (as the model card does)
    opts = {"low_cpu_mem_usage": True} if meta else {"low_cpu_mem_usage": False, "state_dict": load_file(w)}
    model = AutoModel.from_pretrained(M, trust_remote_code=True, use_safetensors=True,
                                      torch_dtype=torch.bfloat16, attn_implementation="eager", **opts).eval()
    return tok, model


class Vision(torch.nn.Module):
    """Global 2048x2048 view -> projected vision tokens [1, hw, 1280] (newline/separator are added on the host)."""

    def __init__(self, model):
        super().__init__()
        m = model.model
        self.sam, self.clip, self.proj = m.sam_model, m.vision_model, m.projector

    def forward(self, image):
        f1 = self.sam(image)
        f2 = self.clip(image, f1)
        return self.proj(torch.cat((f2[:, 1:], f1.flatten(2).permute(0, 2, 1)), dim=-1))
