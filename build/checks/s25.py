NAME = "S25  count parameters the way the sheet does"

def run():
    d, layers = 768, 12
    per_layer = 4 * d * d + 2 * d * (4 * d)
    total = layers * per_layer
    assert per_layer == 7077888, per_layer
    assert total == 84934656, total
    assert abs(total / 1e6 - 84.9) < 0.1
    B, T = 8, 512
    assert B * T == 4096
    tied_table = 50000 * d
    assert tied_table == 38400000
    assert abs(tied_table / 1e6 - 38.4) < 0.1

    # Tying shares one V x d table: it halves the 2Vd pair, not the Vd table.
    tied = total + tied_table
    untied = total + 2 * tied_table
    assert tied == 123_334_656, tied
    assert untied == 161_734_656, untied
    assert untied - tied == tied_table
    assert abs(tied_table / tied - 0.31135) < 1e-4

    # Linear and attention FLOPs per optimisation step, including attention.
    linear_step = 6 * tied * B * T
    attention_step = 12 * layers * d * T * B * T
    step = linear_step + attention_step
    assert linear_step == 3_031_072_505_856, linear_step
    assert attention_step == 231_928_233_984, attention_step
    assert step == 3_263_000_739_840, step
    assert abs(linear_step / 1e12 - 3.031072505856) < 1e-9
    assert abs(step / 1e12 - 3.26300073984) < 1e-9
    assert abs(attention_step / linear_step - 0.0765168875) < 1e-8
    assert abs(step / 1e14 * 1e3 - 32.6300073984) < 1e-6  # ms at 1e14 FLOPs/s
    assert abs(tied / (2 * layers * d) - 6691.3333333333) < 1e-6  # crossover T*

    # 20 tokens/parameter training budget.
    tokens = 20 * tied
    steps = tokens // (B * T)
    train_flops = 6 * tied * tokens
    assert tokens == 2_466_693_120, tokens
    assert tokens == steps * (B * T)
    assert steps == 602_220, steps
    assert train_flops == 1_825_372_484_476_600_320
    assert abs(train_flops / 1e18 - 1.8253724844766003) < 1e-9
    assert abs(train_flops / 1e14 / 3600 - 5.0704791235) < 1e-6  # hours at 1e14

    # Mixed-precision Adam state: bf16 weights 2N, fp32 master 4N, bf16 grads 2N,
    # fp32 moments 8N. Decimal units.
    bf16_weights = 2 * tied
    master = 4 * tied
    grads = 2 * tied
    moments = 8 * tied
    state = bf16_weights + master + grads + moments
    assert bf16_weights == 246_669_312 == grads
    assert master == 493_338_624
    assert moments == 986_677_248
    assert state == 16 * tied == 1_973_354_496
    assert abs(bf16_weights / 1e6 - 246.7) < 0.05
    assert abs(moments / 1e6 - 986.7) < 0.05
    assert abs(state / 1e9 - 1.973354496) < 1e-9

    # Central transient memory: 19d stored tensors + hT attention scores = 27d.
    stored = 19 * d
    scores = 12 * T
    per_token_layer = stored + scores
    assert stored == 14_592 and scores == 6_144
    assert per_token_layer == 20_736 == 27 * d
    activations = layers * B * T * per_token_layer * 2
    logits = B * T * 50000 * 4
    final_ln = B * T * d * 2
    transient = activations + logits + final_ln
    peak = state + transient
    assert activations == 2_038_431_744
    assert logits == 819_200_000
    assert final_ln == 6_291_456
    assert transient == 2_863_923_200
    assert peak == 4_837_277_696
    assert abs(activations / 1e9 - 2.038431744) < 1e-9
    assert abs(logits / 1e9 - 0.8192) < 1e-9
    assert abs(peak / 1e9 - 4.837277696) < 1e-9
    assert peak < 10e9  # baseline is GB-scale, not tens of GB

    # Full B=64 raises activations and logits eightfold, not the state.
    peak_b64 = state + 8 * transient
    assert peak_b64 == 24_884_740_096
    assert abs(peak_b64 / 1e9 - 24.885) < 0.001
