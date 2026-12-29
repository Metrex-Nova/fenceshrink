<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" alt="FenceShrink" width="560">
  </picture>
</h1>

<p align="center">Remove neurons from a ReLU controller without changing its behaviour inside the safe region.</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#install">Install</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#method">Method</a> ·
  <a href="#limits">Limits</a>
</p>

---

A controlled system that is safe stays inside some region of its state space. We call that region the fence. Many neurons only switch outside it, so they can be deleted or merged. Inside the fence the small network and the original give the same output, and a safety proof for either one covers the other.

![Neuron switching lines and the fence for one pendulum controller, and neurons left on five problems](docs/figure.png)

Left: switching lines of one pendulum controller's first layer, with the fence shaded. Right: neurons left after shrinking on the operating box (grey) and on the fence (green), ten controllers per problem.

## Results

Ten networks per problem, 2 × 64 neurons, trained with a ReLU stability penalty. Times are means for [Marabou](https://github.com/NeuralNetworkVerification/Marabou) to settle each network.

| Problem | Left (box) | Left (fence) | Proof, original | Shrinking | Proof, shrunk |
|---|---|---|---|---|---|
| Pendulum | 33% | 13% | 0.84 s | 0.59 s | 0.06 s |
| Cruise control | 52% | 20% | 8.9 s | 0.59 s | 1.6 s |
| Lane keeping | 50% | 18% | 17.8 s | 0.63 s | 3.7 s |
| Drone altitude | 44% | 17% | 6.0 s | 0.70 s | 0.96 s |
| Aircraft pitch | 58% | 22% | 31.1 s | 1.5 s | 7.8 s |

Across all 150 controllers on these problems, the fence always gave the smaller network. Three of the ten drone controllers are unsafe, and Marabou found a counterexample for each.

## Install

```bash
git clone https://github.com/Metrex-Nova/fenceshrink.git
cd fenceshrink
pip install -r requirements.txt
```

## Usage

```python
import numpy as np
from fenceshrink import plant, fence_lp, shrink, prove_safe

p = plant("pendulum")            # or cruise, lane, drone, pitch
H, h, _, _ = fence_lp(p)         # fence: H z <= h

# two hidden layers, one output: [W1, b1, W2, b2, W3, b3]
r = np.random.default_rng(0)
P = [r.normal(size=(16, 2)), r.normal(size=16),
     r.normal(size=(16, 16)) / 4, r.normal(size=16),
     r.normal(size=(1, 16)) / 4, r.normal(size=1)]

small, report = shrink(P, H, h)
print(report)                          # 32 neurons before, 20 after
print(prove_safe(small, p, H, h)[0])   # False: this network is untrained
```

`prove_safe` returns `True` (safe), `False` (unsafe) or `None` (time limit reached).

Command line:

```bash
python -m fenceshrink controller.npz fence.npz small.npz
```

`controller.npz` contains `W1 b1 W2 b2 W3 b3` and `fence.npz` contains `H h`. Scale the states so that the operating box is [-1, 1] in every direction.

## Method

For each first-layer neuron, two linear programs give the range of its input over the fence. Second-layer neurons need a mixed-integer program, solved with HiGHS through SciPy. A neuron that is off everywhere in the fence is deleted. Neurons that are always on behave linearly there and are merged. If the solver fails or runs out of time, the neuron stays.

`prove_safe` splits the fence into small boxes and checks that the next state stays in the fence under the worst disturbance.

## Files

- `fenceshrink/`: the tool
- `tests/`: compares shrunk networks with the originals
- `experiments/`: training, shrinking and verification scripts
- `experiments/results/`: result tables and all trained networks (pickle files)

## Running the experiments

Install `jax` for training and `maraboupy` for the Marabou runs (we used Python 3.11). Training takes a few hours on two cores.

```bash
cd experiments
python run_curved.py    # train 150 controllers
python redo.py          # shrink them
python run_mara.py      # verify with Marabou
python run_mara2.py     # recheck Marabou's counterexamples
```

## Limits

FenceShrink handles networks with two hidden layers and one output. Its proofs use floating-point arithmetic with a 1e-9 tolerance. The box results come from our own implementation of exact reduction.
