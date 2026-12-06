"""S0 GPU benchmark: random-token training throughput and peak VRAM.

Model: Llama-style, hidden 512, 8 layers, 8 heads, SwiGLU 1536, context 4096,
bf16 autocast with fp32 master weights. Every later time estimate depends on
the numbers recorded here.

Usage: python -m songgen.model.bench [--seq 4096] [--steps 8]
Writes data/bench.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

VOCAB = 256


def build_model(seq: int) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=512, intermediate_size=1536,
        num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=8,
        max_position_embeddings=seq, rms_norm_eps=1e-5, use_cache=False,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    return LlamaForCausalLM(cfg)


def bench(batch: int, grad_ckpt: bool, seq: int, steps: int) -> dict:
    result = {"micro_batch": batch, "grad_checkpointing": grad_ckpt, "seq_len": seq}
    model = opt = None
    try:
        model = build_model(seq).cuda().train()
        result["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        if grad_ckpt:
            model.gradient_checkpointing_enable()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95))
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        def step():
            ids = torch.randint(0, VOCAB, (batch, seq), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=ids, labels=ids).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        for _ in range(3):  # warmup
            step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        result["tokens_per_sec"] = round(batch * seq * steps / dt)
        result["peak_vram_GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        result["status"] = "ok"
    except torch.cuda.OutOfMemoryError:
        result["status"] = "OOM"
    finally:
        del model, opt
        torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("data/bench.json"))
    a = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    info = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_GB": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "torch": torch.__version__,
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }
    print(info)
    runs = []
    for ckpt in (False, True):
        for batch in (2, 4):
            r = bench(batch, ckpt, a.seq, a.steps)
            print(r)
            runs.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"device": info, "runs": runs}, indent=2))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
