from transformers import LlamaForCausalLM

model = LlamaForCausalLM.from_pretrained("/cephfs/shared/impact/LLM_models/Llama-3-8B-QServe", dtype="auto",use_safetensors=False)
print(model)