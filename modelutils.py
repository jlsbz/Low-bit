import torch
import torch.nn as nn
#from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts

DEV = torch.device('cuda:0')


def find_layers(module, layers=[nn.Conv2d, nn.Linear], name=''):
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(
            child, layers=layers, name=name + '.' + name1 if name != '' else name1
        ))
    return res

# def find_layers(module, layers=[nn.Linear], name=''):
#     if type(module) in layers:
#         return {name: module}
#     # 🔥 新增：专门处理 GptOssExperts 模块
#     if isinstance(module, GptOssExperts):
#         res = {}
#         # 将 gate_up_proj 和 down_proj 的每个 expert 权重视为一个独立的线性层
#         for i in range(module.num_experts):
#             # gate_up_proj
#             gate_up_layer = nn.Linear(module.hidden_size, 2 * module.expert_dim, bias=True)
#             gate_up_layer.weight.data = module.gate_up_proj.data[i].transpose(0, 1)
#             gate_up_layer.bias.data = module.gate_up_proj_bias.data[i]
#             res[f'{name}.gate_up_proj.{i}'] = gate_up_layer

#             # down_proj
#             down_layer = nn.Linear(module.expert_dim, module.hidden_size, bias=True)
#             down_layer.weight.data = module.down_proj.data[i].transpose(0, 1)
#             down_layer.bias.data = module.down_proj_bias.data[i]
#             res[f'{name}.down_proj.{i}'] = down_layer
#         return res
    
#     res = {}
#     for name1, child in module.named_children():
#         res.update(find_layers(
#             child, layers=layers, name=name + '.' + name1 if name != '' else name1
#         ))
#     return res