NAME = "S25  count parameters the way the sheet does"

def run():
    d, layers = 768, 12
    per_layer = 4 * d * d + 2 * d * (4 * d)
    total = layers * per_layer
    assert per_layer == 7077888, per_layer
    assert abs(total / 1e6 - 84.9) < 0.1
    B, T = 8, 512
    assert B * T == 4096
    flops = 6 * 104e6 * (B * T)
    assert abs(flops / 2.6e12 - 1.0) < 0.02
    tied = 50000 * d
    assert abs(tied / 1e6 - 38.4) < 0.1
