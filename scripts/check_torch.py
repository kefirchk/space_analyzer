"""Check PyTorch installation and available compute device."""

import sys

try:
    import torch
except ImportError as exc:
    print("PyTorch is not installed in the active Python environment.")
    print("Install it with the command from https://pytorch.org/get-started/locally/")
    raise SystemExit(1) from exc

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"CUDA device 0: {torch.cuda.get_device_name(0)}")
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Apple Metal (MPS) is available.")
else:
    device = torch.device("cpu")
    print("No supported GPU backend detected; using CPU.")

try:
    x = torch.randn(2, 2, device=device)
    y = x @ x
    print(f"Tensor operation on {device} succeeded:")
    print(y)
except Exception as exc:  # Report runtime/driver issues clearly.
    print(f"Tensor operation on {device} failed: {exc}")
    raise SystemExit(2) from exc
