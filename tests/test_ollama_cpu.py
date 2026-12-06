"""Test single query to Ollama on CPU (num_gpu=0) to verify zero VRAM allocation."""

import json
import urllib.request
import torch

if __name__ == "__main__":
    vram_before = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    print(f"PyTorch CUDA VRAM allocated before: {vram_before / 1024**2:.1f} MB")

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({
            "model": "llama3.1:latest",
            "prompt": "Output JSON with key 'status' equal to 'ok'.",
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0, "num_gpu": 0, "num_predict": 30}
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            resp = json.loads(r.read())
            print("Response from Ollama on CPU:", resp.get("response"))
    except Exception as e:
        print("Ollama call failed:", e)

    vram_after = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    print(f"PyTorch CUDA VRAM allocated after: {vram_after / 1024**2:.1f} MB")

