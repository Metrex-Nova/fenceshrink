# FenceShrink

Remove the neurons a neural controller never needs inside its safe region, then verify the smaller network.

## The problem

A small ReLU network can steer a car, balance a pendulum or hold a drone at a set height. Before anyone trusts it, someone has to show that it is safe for every state the system can reach, and testing alone can't do that. Formal verifiers can, but their cost climbs quickly with the size of the network.

The expensive part is the switching. A ReLU neuron is either off (its output is zero) or on (it passes its input through). When a verifier can't tell which, it has to consider both cases, and the cases multiply from neuron to neuron. Controllers usually have more neurons than their task requires, so much of this work goes into neurons that hardly matter.

Look at where those neurons switch, and a pattern appears. A safe controller keeps its system within part of the state space. Many of its neurons only switch somewhere else, in states the system never visits. The verifier still pays for them.

So why preserve a network's behaviour everywhere, when safety only depends on the region where the system operates?

## The idea

We call that region the **fence**: a set of states that the system cannot leave once it is inside, whatever the allowed disturbances do. FenceShrink treats the fence as the boundary of what matters. Within it, each neuron falls into one of three groups:

| Inside the fence, the neuron is | FenceShrink |
|---|---|
| always off | deletes it, because it only ever contributes zero |
| always on | merges it with the others like it, because it acts as a plain linear function |
| sometimes on, sometimes off | keeps it |

Each neuron's switching point is a line (or a surface, in higher dimensions) through the state space. If that line misses the fence, the neuron never switches there. Deleting a zero changes nothing, and a sum of linear functions can be computed by a few neurons instead of many. The shrunk network therefore gives the same output as the original at every state in the fence.

Outside the fence the two networks can disagree, and usually will. That is harmless as long as the system stays inside: starting from the same state, under the same disturbances, both controllers produce the same trajectory. A proof that the small network keeps the system in the fence is then also a proof for the original.

<p align="center">
  <img src="docs/figure.png" width="760" alt="Left: a pendulum controller's switching lines, a few crossing the shaded fence and many confined to the corners outside it. Right: neurons left on five problems, lower for the fence than for the operating box.">
</p>

*Left: the state space of a pendulum controller, with the fence shaded. Each line shows where one first-layer neuron switches. Of the 64 neurons, 8 switch inside the fence (solid green), 30 switch only outside it (dashed grey), and 26 never switch in this window. Right: the share of neurons left in 50 controllers after shrinking on the whole operating box (grey) or on the fence (green). Black bars are means.*

The left panel also shows why a fence beats a box. The operating box is the full range allowed by the physical limits. This fence is a slanted band that touches all four sides, so no smaller box can contain it. A method that only looks at input ranges has to keep the neurons that switch in the empty corners.

## Results

We tested five control problems, with ten networks each. Every network has two hidden layers of 64 neurons and was trained with a ReLU stability penalty, which discourages neurons from switching. We shrank each one twice, on the operating box and on the fence. Then we asked [Marabou](https://github.com/NeuralNetworkVerification/Marabou), an independent verifier, to decide whether the controller keeps its system inside the fence.

"Left" is the share of the 128 neurons that remain. Times are means over the ten networks.

| Problem | Left (box) | Left (fence) | Proof, original | Shrinking | Proof, shrunk |
|---|---|---|---|---|---|
| Pendulum | 33% | 13% | 0.84 s | 0.59 s | 0.06 s |
| Cruise control | 52% | 20% | 8.9 s | 0.59 s | 1.6 s |
| Lane keeping | 50% | 18% | 17.8 s | 0.63 s | 3.7 s |
| Drone altitude | 44% | 17% | 6.0 s | 0.70 s | 0.96 s |
| Aircraft pitch | 58% | 22% | 31.1 s | 1.5 s | 7.8 s |

The fence left fewer than half as many neurons as the box on every problem, although both columns start from the same trained networks. Over a wider set of 150 controllers, which adds other network sizes and training settings, the fence gave the smaller network every time.

Fewer switching neurons mean fewer cases to check. For aircraft pitch, the slowest problem here, Marabou's mean time fell from 31.1 s to 7.8 s. For lane keeping it fell from 17.8 s to 3.7 s. Shrinking took under two seconds in both cases, so it paid for itself in a single proof. The pendulum gains little overall, since its original proof already took under a second.

These times compare against the unshrunk networks. Shrinking on the box also speeds up proofs, by less; those times are in `experiments/results/marabou_proofs.csv`.

Three of the ten drone controllers turned out to be unsafe. Marabou found a counterexample for each one, in the original and in the shrunk network alike. The other 47 controllers in the table were proven safe.

## How it works

**First layer.** The input to a first-layer neuron is a linear function of the state, and the fence is described by linear inequalities. Finding the largest and smallest input over the fence is a linear program, which is fast and exact. If the whole range is negative the neuron is always off; if it is positive, always on.

**Second layer.** These neurons see the outputs of the first layer, which bend wherever a first-layer neuron switches. One linear program can't describe that exactly. FenceShrink uses a mixed-integer program instead, with one yes/no variable for each first-layer neuron that still switches. To save time, it first simulates sample states and skips any neuron already seen both on and off. The programs are solved with HiGHS through SciPy.

**Rebuilding.** Always-off neurons are deleted. Always-on neurons in the first layer are replaced by at most as many neurons as there are state variables, and those in the second layer by one.

**When in doubt, keep the neuron.** If the solver fails, runs out of time or contradicts a simulated state, the neuron stays. The network ends up larger than it could be, but still correct.

**Checking safety.** `prove_safe` covers the fence with small boxes. For each box it bounds the network's output and checks that the next state stays in the fence under the worst disturbance, and that the control signal stays within its limits. Boxes that are too coarse to decide are split further.

## Installation

The tool itself needs only NumPy and SciPy.

```bash
git clone https://github.com/Metrex-Nova/fenceshrink.git
cd fenceshrink
pip install -r requirements.txt
```

## Quick start

This example builds a fence for the pendulum, shrinks a random network on it, and checks the result.

```python
import numpy as np
from fenceshrink import plant, fence_lp, shrink, prove_safe

p = plant("pendulum")            # or cruise, lane, drone, pitch, cartpole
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

A network is a list of six arrays: the weights and biases of the first hidden layer, the second hidden layer and the output. Weight matrices have one row per neuron, and the hidden layers use ReLU. States and controls are scaled by their physical limits, so each runs from -1 to 1.

`fence_lp(p)` computes a fence for one of the built-in systems. It returns `H` and `h`, which describe the states `z` with `H z <= h`, followed by the number of steps it took and a numerical margin. The fence is guaranteed for a simple linear controller, with some room for error. Whether *your* network also respects it is what `prove_safe` decides.

`shrink(P, H, h)` returns the smaller network, in the same six-array format, and a report with the neuron counts and the time taken.

`prove_safe(P, p, H, h)` returns the verdict, the time in seconds and the number of boxes examined. The verdict is one of:

- `True`: safe. From every state in the fence, the next state is in the fence and the control stays within its limits.
- `False`: unsafe. A state was found where one of these fails.
- `None`: undecided. The check ran out of time (120 s by default) or needed too many boxes. The controller may still be safe.

## Command line

To shrink a network saved on disk, without writing Python:

```bash
python -m fenceshrink controller.npz fence.npz small.npz
```

`controller.npz` holds the arrays `W1 b1 W2 b2 W3 b3`, and `fence.npz` holds `H h`. The shrunk network is written to `small.npz` and the report is printed. You can supply a fence from another tool, provided it lies inside the [-1, 1] box.

## Running the experiments

Training uses `jax`, and the Marabou runs use `maraboupy`, which we ran on Python 3.11. Neither is in `requirements.txt`. Training takes a few hours on two cores. Run the scripts in this order, since each one reads the output of an earlier one:

```bash
cd experiments
python run_curved.py    # train 170 controllers
python redo.py          # shrink them
python run_mara.py      # verify with Marabou
python run_mara2.py     # recheck Marabou's counterexamples
```

The last step is there because Marabou sometimes reports a counterexample that the real network does not reproduce. The script tests each one on the network and asks again if it was false.

Our tables and trained networks are already in `experiments/results/`, so you can inspect them without retraining. The networks are pickle files; as with any pickle, load them only if you trust the source.

## Limitations

**Network shape.** Only networks with two hidden layers and one output are supported. Deeper networks, or controllers with several outputs, need changes to the code.

**Numerical proofs.** The checks use floating-point arithmetic with a 1e-9 tolerance. They are not a substitute for a formally certified proof if your application requires one.

**The baseline.** The box results come from our own implementation of exact reduction, so the table compares two regions under one method. It is not a benchmark against other reduction tools.

**Larger systems.** The five problems have two or three state variables. We also tried cart-pole, which has four. The fence shrank those networks too, but nearly all of their safety proofs timed out. Expect proof time to be the obstacle as the number of states grows. The cart-pole runs are in `experiments/results/curved_controllers.csv`.

**Built-in systems.** `fence_lp` and `prove_safe` work with the six systems in `fenceshrink/plants.py`. To use your own, you need to describe it in the same form.

## Repository layout

| Path | Contents |
|---|---|
| `fenceshrink/` | the tool |
| `tests/` | checks that shrunk networks match the originals and get the same verdict |
| `experiments/` | training, shrinking and verification scripts |
| `experiments/results/` | result tables, and the original and shrunk networks |
| `docs/` | the figure above |
