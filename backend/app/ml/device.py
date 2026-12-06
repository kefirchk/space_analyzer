from __future__ import annotations


def resolve_device(preference: str = "auto") -> str:
    choice = (preference or "auto").lower()
    try:
        import torch
    except ImportError:
        return "cpu"
    if choice == "cpu":
        return "cpu"
    if choice == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
