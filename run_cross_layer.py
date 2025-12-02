import os
import time
import torch
import torch.nn as nn
import logging
from bigptq_cross_layer import BRAGPTQ
from binary_arb import Binarization
from modelutils import find_layers
from datautils import get_tokenizer, get_loaders
import transformers

def setup_logger(log_file):
    """
    Set up logging configuration with both console and file handlers.
    
    Args:
        log_file: Path to the log file
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def get_model(model):
    """
    Load and initialize model based on model name/path.
    
    Args:
        model: Model name or path
        
    Returns:
        Loaded model with appropriate configuration
    """
    import torch

    def skip(*args, **kwargs):
        pass

    torch.nn.init.kaiming_uniform_ = skip
    torch.nn.init.uniform_ = skip
    torch.nn.init.normal_ = skip
    
    if "opt" in model:
        from transformers import OPTForCausalLM
        model = OPTForCausalLM.from_pretrained(model, dtype="auto")
        model.seqlen = model.config.max_position_embeddings
    elif "llama" in model.lower():
        from transformers import LlamaForCausalLM
        model = LlamaForCausalLM.from_pretrained(model, dtype="auto", low_cpu_mem_usage=True)
        model.seqlen = 2048
    return model


def is_shared_expert(layer_name):
    """
    Check if a layer is a shared expert (requires original quantization method).
    
    Args:
        layer_name: Name of the layer
        
    Returns:
        True if it's a shared expert layer, False otherwise
    """
    return 'shared_expert' in layer_name

def is_regular_expert(layer_name):
    """
    Check if a layer is a regular expert (requires joint decomposition quantization).
    
    Args:
        layer_name: Name of the layer
        
    Returns:
        True if it's a regular expert layer, False otherwise
    """
    return ('mlp.experts' in layer_name or 'block_sparse_moe.experts' in layer_name) and not is_shared_expert(layer_name)

def extract_expert_info(layer_name):
    """
    Extract expert information from layer name.
    
    Args:
        layer_name: Name of the layer
        
    Returns:
        Tuple of (expert_idx, layer_type) or (None, None) if not an expert layer
    """
    if 'mlp.experts' in layer_name:
        # Example: "mlp.experts.0.gate_proj" -> expert_idx=0, layer_type="gate_proj"
        parts = layer_name.split('.')
        expert_idx_pos = parts.index('experts') + 1
        expert_idx = int(parts[expert_idx_pos])
        layer_type = '.'.join(parts[expert_idx_pos + 1:])
        return expert_idx, layer_type
    elif 'block_sparse_moe.experts' in layer_name:
        # Example: "block_sparse_moe.experts.0.w1" -> expert_idx=0, layer_type="w1"  
        parts = layer_name.split('.')
        expert_idx_pos = parts.index('experts') + 1
        expert_idx = int(parts[expert_idx_pos])
        layer_type = '.'.join(parts[expert_idx_pos + 1:])
        return expert_idx, layer_type
    return None, None

def group_layers_by_type(subset):
    """
    Group layers by type: normal layers, shared experts, regular experts.
    
    Args:
        subset: Dictionary of layer names and objects
        
    Returns:
        Tuple of (normal_layers, shared_experts, regular_experts)
    """
    normal_layers = {}        # Normal layers
    shared_experts = {}       # Shared expert layers
    regular_experts = {}      # Regular expert layers {layer_type: {expert_idx: (name, layer)}}
    
    for name, layer in subset.items():
        if is_shared_expert(name):
            shared_experts[name] = layer
        elif is_regular_expert(name):
            expert_idx, layer_type = extract_expert_info(name)
            if layer_type not in regular_experts:
                regular_experts[layer_type] = {}
            regular_experts[layer_type][expert_idx] = (name, layer)
        else:
            normal_layers[name] = layer
    
    return normal_layers, shared_experts, regular_experts

def group_layers_by_matrix_type(subset):
    """
    Group layers by matrix type: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj, etc.
    
    Args:
        subset: Dictionary of layer names and objects
        
    Returns:
        Dictionary with matrix type as keys and list of (name, layer) tuples as values
    """
    matrix_groups = {}
    
    for name, layer in subset.items():
        # Extract matrix type
        if 'q_proj' in name:
            matrix_type = 'q_proj'
        elif 'k_proj' in name:
            matrix_type = 'k_proj'
        elif 'v_proj' in name:
            matrix_type = 'v_proj'
        elif 'o_proj' in name:
            matrix_type = 'o_proj'
        elif 'gate_proj' in name:
            matrix_type = 'gate_proj'
        elif 'up_proj' in name:
            matrix_type = 'up_proj'
        elif 'down_proj' in name:
            matrix_type = 'down_proj'
        elif 'fc1' in name:
            matrix_type = 'fc1'
        elif 'fc2' in name:
            matrix_type = 'fc2'
        else:
            matrix_type = 'other'
        
        if matrix_type not in matrix_groups:
            matrix_groups[matrix_type] = []
        matrix_groups[matrix_type].append((name, layer))
    
    return matrix_groups

def extract_layer_index(layer_name):
    """
    Extract layer index from layer name.
    
    Args:
        layer_name: Name of the layer
        
    Returns:
        Layer index (int), defaults to 0 if not found
    """
    import re
    # Match patterns like "model.layers.0.self_attn.q_proj" or "model.decoder.layers.0.fc1"
    match = re.search(r'layers\.(\d+)\.', layer_name)
    if match:
        return int(match.group(1))
    return 0

@torch.no_grad()
def quant_sequential(model, dataloader, dev, args):
    """
    Perform sequential quantization with cross-layer joint decomposition.
    
    Args:
        model: Model to quantize
        dataloader: Calibration data loader
        dev: Device to use for quantization
        args: Arguments containing quantization configuration
    """
    print("Starting cross-layer dense model quantization...")

    for name, module in model.named_modules():
        module.global_name = args.model + name

    use_cache = model.config.use_cache
    model.config.use_cache = False
    
    # Model-specific layer setup
    if "opt" in args.model:
        layers = model.model.decoder.layers
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
    elif "llama" in args.model.lower():
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
    elif "qwen1.5" in args.model.lower():
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    elif "qwen3" in args.model.lower():
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    elif "mixtral" in args.model.lower():
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        model.model.rotary_emb = model.model.rotary_emb.to(dev)
    elif "deepseek" in args.model.lower():
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
            model.model.rotary_emb = model.model.rotary_emb.to(dev)
    elif "olmoe" in args.model.lower():
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
            model.model.rotary_emb = model.model.rotary_emb.to(dev)

    layers[0] = layers[0].to(dev)
    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0, 
        "inps": inps,
        "kwargs": None
    }

    class Catcher(nn.Module):
        """Helper class to capture input data and kwargs."""
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["kwargs"] = kwargs
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            raise ValueError

    # Capture input data
    layers[0] = Catcher(layers[0])
    for batch in dataloader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module

    # Move embeddings back to CPU
    layers[0] = layers[0].cpu()
    if "opt" in args.model:
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.cpu()
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.cpu()
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.cpu()
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.cpu()
    elif "llama" in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
    elif "qwen1.5" in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        model.model.rotary_emb = model.model.rotary_emb.cpu()
    elif "qwen3" in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        model.model.rotary_emb = model.model.rotary_emb.cpu()
    elif "mixtral" in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        model.model.rotary_emb = model.model.rotary_emb.cpu()
    elif "deepseek" in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
            model.model.rotary_emb = model.model.rotary_emb.cpu()
    elif "olmoe" in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
            model.model.rotary_emb = model.model.rotary_emb.cpu()
    elif 'gpt-oss' in args.model.lower():
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        if hasattr(model.model, 'rotary_emb') and model.model.rotary_emb is not None:
            model.model.rotary_emb = model.model.rotary_emb.cpu()
    torch.cuda.empty_cache()

    outs = torch.zeros_like(inps)
    attention_mask = cache["attention_mask"]
    print("Ready.")

    layer_kwargs = cache["kwargs"]
    # Ensure tensors in kwargs are on correct device
    for k, v in layer_kwargs.items():
        if isinstance(v, torch.Tensor):
            layer_kwargs[k] = v.to(dev)
    
    # Collect all layers' matrix information
    all_layers_matrices = {}  # {matrix_type: [(layer_idx, name, layer_obj, weight_data)]}
    
    print("Collecting matrix information from all layers...")
    for i in range(len(layers)):
        print(f"Scanning layer {i}...")
        layer = layers[i].to(dev)
        subset = find_layers(layer)
        
        matrix_groups = group_layers_by_matrix_type(subset)
        
        for matrix_type, layer_list in matrix_groups.items():
            if matrix_type not in all_layers_matrices:
                all_layers_matrices[matrix_type] = []
            
            for name, layer_obj in layer_list:
                all_layers_matrices[matrix_type].append({
                    'layer_idx': i,
                    'name': name,
                    'layer_obj': layer_obj,
                    'weight_data': layer_obj.weight.data.clone()
                })
        
        layers[i] = layer.cpu()
        torch.cuda.empty_cache()
    
    # Print statistics
    print("\nMatrix type statistics:")
    for matrix_type, matrices in all_layers_matrices.items():
        print(f"  {matrix_type}: {len(matrices)} matrices")
    
    # Create cross-layer joint decomposition weight dictionary
    cross_layer_weights_dict = {}
    for matrix_type, matrices in all_layers_matrices.items():
        if len(matrices) > 1:  # Only perform joint decomposition for types with multiple matrices
            cross_layer_weights_dict[matrix_type] = [m['weight_data'] for m in matrices]
            print(f"Preparing joint decomposition for {matrix_type}: {len(cross_layer_weights_dict[matrix_type])} matrices")
    
    # Create global shared data dictionary
    global_shared_data = {}
    for matrix_type in cross_layer_weights_dict.keys():
        global_shared_data[matrix_type] = {}
    
    # Start layer-by-layer quantization with cross-layer joint decomposition
    for i in range(len(layers)):
        print(f"\nProcessing layer {i}/{len(layers)-1}")
        layer = layers[i].to(dev)
        subset = find_layers(layer)
        
        matrix_groups = group_layers_by_matrix_type(subset)
        
        gptq = {}
        
        # Create BRAGPTQ instance for each matrix
        for matrix_type, layer_list in matrix_groups.items():
            for name, layer_obj in layer_list:
                braq_quantizer = Binarization(
                    layer_obj.weight,
                    method=args.low_quant_method,
                    groupsize=args.blocksize,
                )
                
                # Check if cross-layer joint decomposition is needed
                if matrix_type in cross_layer_weights_dict and len(cross_layer_weights_dict[matrix_type]) > 1:
                    # Find current matrix index within same type matrices
                    matrix_index = None
                    for idx, matrix_info in enumerate(all_layers_matrices[matrix_type]):
                        if matrix_info['layer_idx'] == i and matrix_info['name'] == name:
                            matrix_index = idx
                            break
                    
                    print(f"  Creating cross-layer joint decomposition quantizer: {name} (type: {matrix_type}, index: {matrix_index})")
                    gptq[name] = BRAGPTQ(
                        layer_obj,
                        braq_quantizer,
                        salient_metric=args.salient_metric,
                        disable_gptq=args.disable_gptq,
                        method=args.low_quant_method,
                        order2_group=args.order2_group,
                        # Cross-layer joint decomposition parameters
                        is_cross_layer=True,
                        cross_layer_weights_dict=cross_layer_weights_dict,
                        matrix_type_name=matrix_type,
                        matrix_index=matrix_index,
                        cross_layer_shared_data=global_shared_data[matrix_type],
                        svd_rank=args.svd_rank,
                        quantize_us=args.quantize_us,
                        us_quantize_bits=args.us_bits,
                        normalize_us=args.normalize_us,
                        normalize_v=args.normalize_v,
                    )
                else:
                    # Independent quantization
                    print(f"  Creating independent quantizer: {name} (type: {matrix_type})")
                    gptq[name] = BRAGPTQ(
                        layer_obj,
                        braq_quantizer,
                        salient_metric=args.salient_metric,
                        disable_gptq=args.disable_gptq,
                        method=args.low_quant_method,
                        order2_group=args.order2_group,
                        is_cross_layer=False,
                        quantize_us=args.quantize_us,
                        us_quantize_bits=args.us_bits,
                        normalize_us=args.normalize_us,
                        normalize_v=args.normalize_v,
                    )
        
        # Add batch data
        def add_batch(name):
            def tmp(_, inp, out):
                gptq[name].add_batch(inp[0].data, out.data)
            return tmp

        handles = []
        for name in gptq:
            handles.append(subset[name].register_forward_hook(add_batch(name)))
        
        print("  Collecting activation data...")
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]

        for h in handles:
            h.remove()

        # Quantize by matrix type groups
        print("  Starting quantization...")
        for matrix_type, layer_list in matrix_groups.items():
            if matrix_type in cross_layer_weights_dict and len(cross_layer_weights_dict[matrix_type]) > 1:
                print(f"    Cross-layer joint quantization for {matrix_type} matrix group...")
            else:
                print(f"    Independent quantization for {matrix_type} matrices...")
            
            for name, _ in layer_list:
                if name in gptq:
                    print(f"      Quantizing: {name}")
                    info = gptq[name].fasterquant(
                        percdamp=args.percdamp, 
                        blocksize=args.blocksize,
                        num_p=args.num_p,
                        use_normalization=args.norm,
                        use_null_space=args.null_space,
                    )
                    print(f"        Quantization error: {info['error']:.6f}")
                    gptq[name].free()
        
        # Forward pass validation
        print("  Validating quantization results...")
        for j in range(args.nsamples):
            outs[j] = layer(inps[j].unsqueeze(0), **layer_kwargs)[0]

        layers[i] = layer.cpu()
        del layer
        del gptq
        torch.cuda.empty_cache()

        inps, outs = outs, inps

    model.config.use_cache = use_cache
    print("Cross-layer dense model quantization completed!")

def save_quantized_model(model, save_path):
    """
    Save quantized model, creating directory if it doesn't exist.
    
    Args:
        model: Model to save
        save_path: Path to save the model
    """
    # Check and create directory
    if not os.path.exists(save_path):
        os.makedirs(save_path, exist_ok=True)
        print(f"Created directory: {save_path}")
    
    # Save model
    print(f"Saving quantized model to {save_path}...")
    model.save_pretrained(save_path)
    print("Model saved successfully!")


if __name__ == "__main__":
    import argparse

    def str2bool(v):
        """Convert string to boolean value."""
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    parser = argparse.ArgumentParser()

    # Basic parameters
    parser.add_argument(
        "--model", 
        type=str, 
        help="Model path or HuggingFace model name"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["wikitext2", "ptb", "c4"],
        help="Calibration dataset",
    )
    parser.add_argument(
        "--low_quant_method",
        type=str,
        choices=["arb", "arb-x", 'arb-rc', 'braq'],
        help="Low-bit quantization method",
    )

    # Quantization parameters
    parser.add_argument(
        "--seed", 
        type=int, 
        default=0, 
        help="Random seed"
    )
    parser.add_argument(
        "--nsamples", 
        type=int, 
        default=128, 
        help="Number of calibration samples"
    )
    parser.add_argument(
        "--percdamp",
        type=float,
        default=0.01,
        help="Hessian damping percentage",
    )
    parser.add_argument(
        "--blocksize",
        type=int,
        default=128,
        help="Block size",
    )
    parser.add_argument(
        "--num_p",
        type=int,
        default=1,
        help="Number of divisions for non-salient weights",
    )
    parser.add_argument(
        "--order2_group",
        action='store_true',
        help="Division for salient weights",
    )

    # Cross-layer related parameters
    parser.add_argument(
        "--svd_rank",
        type=int,
        default=None,
        help="SVD rank for cross-layer joint decomposition",
    )

    # Other parameters
    parser.add_argument(
        "--salient_metric",
        type=str,
        default="hessian",
        choices=["hessian", "fisher"],
        help="Saliency metric method",
    )
    parser.add_argument(
        "--disable_gptq",
        action="store_true",
        help="Disable GPTQ for quantization",
    )
    parser.add_argument(
        "--norm", action="store_true", help="Whether to use normalization"
    )
    parser.add_argument(
        "--null_space", action="store_true", help="Whether to use null space compensation"
    )

    # Save and evaluation
    parser.add_argument(
        "--save", 
        type=str, 
        default=None,
        help="Path to save quantized model"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Evaluate model after quantization"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use for quantization",
    )
    parser.add_argument(
        "--log_wandb", action="store_true", help="Whether to log to wandb"
    )
    parser.add_argument('--quantize-us', action='store_true', 
                    help='Enable per-channel quantization of US matrix')
    parser.add_argument('--us-bits', type=int, default=4, 
                    help='Number of bits for US matrix quantization (default: 4)')
    # Separate normalization control for US and V
    parser.add_argument('--normalize-us', action='store_true', 
                        help='Enable normalization for US matrix in cross-layer decomposition')
    parser.add_argument('--normalize-v', action='store_true', 
                        help='Enable normalization for V matrix in cross-layer decomposition')
    args = parser.parse_args()

    # Print configuration
    print("=" * 50)
    print("Cross-Layer Quantization Configuration:")
    print(f"  Model: {args.model}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Quantization method: {args.low_quant_method}")
    print(f"  SVD rank: {args.svd_rank}")
    print(f"  Block size: {args.blocksize}")
    print(f"  Damping: {args.percdamp}")
    print(f"  Samples: {args.nsamples}")
    print(f"  Normalization: {args.norm}")
    print(f"  Null space optimization: {args.null_space}")
    print(f"  US normalization: {'Enabled' if args.normalize_us else 'Disabled'}")
    print(f"  V normalization: {'Enabled' if args.normalize_v else 'Disabled'}")
    print(f"  US quantization: {'Enabled' if args.quantize_us else 'Disabled'}")
    if args.quantize_us:
        print(f"  US quantization bits: {args.us_bits}")
    print("=" * 50)
    
    dev = args.device
    
    # Setup logging
    log_file = "./log_cross_layer/quantization_"+str(args.us_bits)+".log"
    log_path = os.path.dirname(log_file)
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    logger = setup_logger(log_file)
    
    # Load model and data
    model = get_model(args.model)
    dataloader, testloader = get_loaders(
        args.dataset, 
        nsamples=args.nsamples,
        seed=args.seed, 
        model=args.model, 
        seqlen=model.seqlen
    )
    print("Model and data loaded successfully.")

    # Execute quantization
    start_time = time.time()
    quant_sequential(model, dataloader, dev, args)
    end_time = time.time()
    
    print(f"\nQuantization completed! Time elapsed: {end_time - start_time:.2f} seconds")

    # Save model
    if args.save:
        save_quantized_model(model, args.save)

    # Evaluate model
    if args.eval:
        for dataset in ["wikitext2","c4"]:
            dataloader, testloader = get_loaders(
                dataset, seed=args.seed, seqlen=model.seqlen, model=args.model
            )
            print(dataset)
            if "opt" in args.model:
                from eval_ppl_utils import opt_eval
                opt_eval(model, testloader, dev, dataset, args.log_wandb)
            elif "llama" in args.model.lower():
                from eval_ppl_utils import llama_eval
                llama_eval(model, testloader, dev, dataset, args.log_wandb)

    print("All tasks completed!")