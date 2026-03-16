import torch
import torch.nn.utils.prune as prune
import copy

def compress_model(model, mode='moderate'):
    model_copy = copy.deepcopy(model)
    amount = 0.3 if mode == 'moderate' else 0.6  # Paper Table 10
    for name, module in model_copy.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')
    
    # INT8 quant (post-training)
    model_copy.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model_copy, inplace=True)
    torch.quantization.convert(model_copy, inplace=True)
    
    return model_copy

def measure_size_latency(model, dummy_input):
    param_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    with torch.no_grad():
        start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            start.record()
        model(dummy_input)
        if torch.cuda.is_available():
            end.record()
            torch.cuda.synchronize()
            latency = start.elapsed_time(end)
    print(f'Size: {param_size:.2f}MB')
    return param_size, latency if 'latency' in locals() else 0

