"""Prompt building shared by the CPU reference and the NPU run: model.infer's global-view path at 1024px, crop_mode=False."""
import math

import torch
from PIL import Image, ImageOps

PROMPT = "<image> SVG:"
IMAGE_TOKEN = 128815
SIZE = 1024


def prepare(tok, image_path):
    """-> (input_ids [n], images_seq_mask [n] bool, image [1,3,SIZE,SIZE] bf16) exactly as infer() builds them."""
    from torchvision import transforms
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    view = ImageOps.pad(img, (SIZE, SIZE), color=(127, 127, 127))
    x = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])(view)
    before, after = PROMPT.split("<image>")
    q = math.ceil((SIZE // 16) / 4)                                  # 16 queries per side
    image_ids = ([IMAGE_TOKEN] * q + [IMAGE_TOKEN]) * q + [IMAGE_TOKEN]
    ids = [0] + tok.encode(before, add_special_tokens=False) + image_ids + tok.encode(after, add_special_tokens=False)
    mask = [False] * (1 + len(tok.encode(before, add_special_tokens=False))) + [True] * len(image_ids)
    mask += [False] * (len(ids) - len(mask))
    return torch.tensor(ids), torch.tensor(mask), x[None].to(torch.bfloat16)


def image_rows(model, feats):
    """projected vision tokens [1, 256, H] -> the 273 rows infer() scatters into the prompt (row newlines + view separator)"""
    m = model.model
    h = int(feats.shape[1] ** 0.5)
    g = feats[0].view(h, h, -1)
    g = torch.cat([g, m.image_newline[None, None, :].expand(h, 1, g.shape[-1]).to(g.dtype)], dim=1).view(-1, g.shape[-1])
    return torch.cat([g, m.view_seperator[None, :].to(g.dtype)], dim=0)
