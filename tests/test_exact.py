"""Shrunk and original networks agree inside the fence; the proof verdicts agree."""
import numpy as np
from fenceshrink import shrink, net, plant, fence_lp, prove_safe
from fenceshrink.shrink import sample
def test_random_networks():
    p = plant("pendulum"); H, h, _, _ = fence_lp(p); r = np.random.default_rng(0)
    for _ in range(5):
        P = [r.normal(size=(16, 2)), r.normal(size=16), r.normal(size=(16, 16)) / 4, r.normal(size=16), r.normal(size=(1, 16)) / 4, r.normal(size=1)]
        Q, rep = shrink(P, H, h); S = sample(H, h, 20000, r)
        assert rep["after"] <= rep["before"] and np.abs(net(P, S) - net(Q, S)).max() < 1e-9
        assert prove_safe(P, p, H, h)[0] == prove_safe(Q, p, H, h)[0]
