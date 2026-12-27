

def test_soft_probability_survives_extreme_real_world_values():
    """Regression (round-5 real-footage benchmark): a distant person with near-zero shoulder width gave
    a margin beyond +-709 and math.exp overflowed, stopping the whole live session."""
    import math
    from ceapp.research.uncertainty import _sigmoid, soft_probability
    assert soft_probability(-1e9, 0.45, 0.1, 0.9) == soft_probability(-1e9, 0.45, 0.1, 0.9)
    assert 0.0 <= soft_probability(-1e9, 0.45, 0.1, 0.9) < 0.1
    assert 0.9 < soft_probability(1e9, 0.45, 0.1, 0.9) <= 1.0
    assert _sigmoid(float("nan")) == 0.5 and _sigmoid(math.inf) == 1.0 and _sigmoid(-math.inf) < 1e-300
