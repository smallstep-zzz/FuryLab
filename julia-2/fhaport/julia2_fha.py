"""Julia-2 -> FHA Qwen3.5 순차(한 토큰) 런타임 어댑터 초안. FHA 코드는 수정하지 않는다."""
import sys, torch
sys.path.insert(0, "/work/julia2"); sys.path.insert(0, "/work/fha")
from safetensors import safe_open
from transformers import AutoConfig, Qwen3_5ForCausalLM

SRC = "/work/julia2/src"


def build_model(dtype=torch.bfloat16):
    """HF Qwen3_5ForCausalLM(text) + Julia-2 trunk 가중치; lm_head 자리에 255-way readout(bias 포함)."""
    cfg = AutoConfig.from_pretrained(SRC + "/trunk", local_files_only=True)
    model = Qwen3_5ForCausalLM(cfg.text_config).to(dtype).eval()
    sd = {}
    with safe_open(SRC + "/model.safetensors", "pt") as f:
        for k in f.keys():
            if k.startswith("trunk.language_model."):
                sd["model." + k[len("trunk.language_model."):]] = f.get_tensor(k).to(dtype)
        readout = (f.get_tensor("readout.weight").to(dtype), f.get_tensor("readout.bias").to(dtype))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert missing == ["lm_head.weight"] and not unexpected, (missing, unexpected)
    head = torch.nn.Linear(cfg.text_config.hidden_size, readout[0].shape[0], bias=True).to(dtype)
    head.weight = torch.nn.Parameter(readout[0], requires_grad=False); head.bias = torch.nn.Parameter(readout[1], requires_grad=False)
    model.lm_head = head   # 원본 readout은 fp32; NPU에서는 bf16(우리 T=128 패키지와 같은 편차)
    return model.requires_grad_(False)


class Julia2Sequential:
    """한 토큰씩 prefill. 마지막 토큰에서만 readout을 NPU에서 CPU로 가져온다."""

    def __init__(self, capacity=2048, page_size=512, progress=None):
        from compiler_engine.qwen35_paged_runtime import QwenPagedRuntime
        self.rt = QwenPagedRuntime(build_model(), capacity=capacity, page_size=page_size, progress=progress)

    def logits(self, ids):
        self.rt.reset()
        out = None
        for i, t in enumerate(ids):
            out = self.rt.step(int(t), return_logits=(i == len(ids) - 1))
        return out  # [255] float32

    def probabilities(self, ids, n_options):
        return torch.softmax(self.logits(ids)[:n_options], 0).tolist()

    # 질문 분기: 상태 텐서는 함수형(스텝마다 새 텐서)이라 체크포인트는 참조 저장뿐이다.
    def prefix(self, ids):
        self.rt.reset()
        for t in ids:
            self.rt.step(int(t), return_logits=False)
        self.rt.save_prefix()

    def ask(self, prefix_ids, suffix_ids, n_options):
        n = self.rt.restore_prefix(list(prefix_ids) + list(suffix_ids))
        assert n == len(prefix_ids), "prefix checkpoint missing"
        out = None
        for i, t in enumerate(suffix_ids):
            out = self.rt.step(int(t), return_logits=(i == len(suffix_ids) - 1))
        return torch.softmax(out[:n_options], 0).tolist()
