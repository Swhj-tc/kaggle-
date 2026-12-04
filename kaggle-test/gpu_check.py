import json, subprocess, sys

result = {"ok": False}

try:
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
    result["nvidia_smi"] = smi.stdout.strip()
    result["nvidia_smi_error"] = smi.stderr.strip()
except Exception as e:
    result["nvidia_smi_error"] = str(e)

try:
    import torch
    result["torch_version"] = torch.__version__
    result["cuda_available"] = torch.cuda.is_available()
    result["cuda_device_count"] = torch.cuda.device_count()
    if torch.cuda.is_available():
        result["cuda_device_name"] = torch.cuda.get_device_name(0)
        x = torch.randn(1024, 1024, device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        result["matmul_ok"] = bool(y.shape == (1024, 1024))
    result["ok"] = bool(result.get("cuda_available"))
except Exception as e:
    result["torch_error"] = str(e)

with open("/kaggle/working/gpu_check.json", "w") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

print(json.dumps(result, ensure_ascii=False, indent=2))
