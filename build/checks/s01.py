import numpy as np
from .common import close
NAME = "S01  shapes: linear(x, W)"

def linear(x, W):
    assert x.shape[-1] == W.shape[0], f"inner dims {x.shape[-1]} vs {W.shape[0]}"
    return x @ W

def run():
    x = np.zeros((8, 20, 512)); W = np.zeros((512, 64))
    out = linear(x, W)
    assert out.shape == (8, 20, 64), out.shape
    params = 512 * 64 + 64
    assert params == 32832, params
    assert close(params, 512 * 64 + 64)

    # Transformer block (h=4, d_h=64, d=512): attention, MLP and LayerNorm subtotals.
    qkv = 3 * (512 * 256 + 256)
    wo = 256 * 512 + 512
    attn = qkv + wo
    ffn = (512 * 2048 + 2048) + (2048 * 512 + 512)
    ln = 2 * 2 * 512
    assert (qkv, wo, attn, ffn, ln) == (393_984, 131_584, 525_568, 2_099_712, 2_048)
    assert attn + ffn + ln == 2_627_328
