"""Model construction (S8): Llama-style decoder, ~27M parameters."""

from __future__ import annotations

from transformers import LlamaConfig, LlamaForCausalLM

from ..tokens import vocab as V


def padded_vocab(multiple: int = 8) -> int:
    """Vocabulary size rounded up so the embedding/logit matmuls stay tensor-core friendly."""
    return -(-V.VOCAB_SIZE // multiple) * multiple


def model_config(max_position: int = 4096, dropout: float = 0.1, hidden: int = 512,
                 layers: int = 8, heads: int = 8, ffn: int = 1536) -> LlamaConfig:
    cfg = LlamaConfig(
        vocab_size=padded_vocab(), hidden_size=hidden, intermediate_size=ffn,
        num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
        max_position_embeddings=max_position, rms_norm_eps=1e-5, attention_dropout=dropout,
        pad_token_id=V.PAD, bos_token_id=V.BOS, eos_token_id=V.EOS,
        tie_word_embeddings=True, use_cache=False,
    )
    cfg._attn_implementation = "sdpa"
    return cfg


def build_model(**kw) -> LlamaForCausalLM:
    return LlamaForCausalLM(model_config(**kw))


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
