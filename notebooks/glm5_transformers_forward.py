import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/home/admin/yyf/ckpts/GLM-5-FP8"
MODEL_PATH = "/home/admin/yyf/ckpts/GLM-5-FP8-pruned-spare_E128"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="auto",
    max_memory={i: "115GiB" for i in range(torch.cuda.device_count())} | {"cpu": "200GiB"},
    offload_state_dict=True,
    offload_folder="/tmp/glm5_offload",
    low_cpu_mem_usage=True,
    local_files_only=True,
).eval()

messages = [{"role": "user", "content": "Hello! Please reply with one short sentence."}]

enc = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
    # 有的版本默认 return_dict=True，有的需要显式写；写上更稳
    return_dict=True,
)

with torch.inference_mode():
    out = model.generate(
        **enc,                 # ✅ 关键：把 input_ids / attention_mask 一起传进去
        max_new_tokens=64,
        do_sample=False,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=getattr(tokenizer, "pad_token_id", tokenizer.eos_token_id),
    )

# 只解码新增 tokens
input_ids = enc["input_ids"]
new_tokens = out[0, input_ids.shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))