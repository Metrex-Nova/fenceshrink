"""python -m fenceshrink controller.npz fence.npz small.npz   (arrays W1 b1 W2 b2 W3 b3 ; H h)"""
import sys, json, numpy as np
from .shrink import shrink
if len(sys.argv) != 4: sys.exit(__doc__)
N = np.load(sys.argv[1]); F = np.load(sys.argv[2]); K = ["W1", "b1", "W2", "b2", "W3", "b3"]
Q, rep = shrink([N[k] for k in K], F["H"], F["h"]); np.savez(sys.argv[3], **dict(zip(K, Q))); print(json.dumps(rep, indent=1))
