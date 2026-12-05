# SPDX-License-Identifier: Apache-2.0
"""Julia-2 trunk (Qwen3.5-style text decoder) + 255-way readout from the packaged weights."""
from pathlib import Path
import torch

READOUT = 255


def build_model(weights_dir, dtype=torch.bfloat16):
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3_5ForCausalLM
    weights_dir = Path(weights_dir)
    cfg = AutoConfig.from_pretrained(weights_dir, local_files_only=True)
    model = Qwen3_5ForCausalLM(cfg.text_config).to(dtype).eval()
    state, readout = {}, None
    with safe_open(str(weights_dir / 'model.safetensors'), 'pt') as f:
        for key in f.keys():
            if key.startswith('trunk.language_model.'):
                state['model.' + key[len('trunk.language_model.'):]] = f.get_tensor(key).to(dtype)
        readout = (f.get_tensor('readout.weight').to(dtype), f.get_tensor('readout.bias').to(dtype))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing != ['lm_head.weight'] or unexpected:
        raise ValueError('Packaged weights do not match the Julia-2 trunk: %s %s' % (missing, unexpected))
    head = torch.nn.Linear(cfg.text_config.hidden_size, readout[0].shape[0], bias=True).to(dtype)
    if head.out_features != READOUT:
        raise ValueError('Unexpected readout width')
    head.weight = torch.nn.Parameter(readout[0], requires_grad=False)
    head.bias = torch.nn.Parameter(readout[1], requires_grad=False)
    model.lm_head = head
    return model.requires_grad_(False)
