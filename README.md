# Balanced k-means with quantum annealing

This project solves **balanced k-means clustering** as a QUBO (Quadratic
Unconstrained Binary Optimization) problem and compares several ways of solving it:

- simulated quantum annealing on the CPU (OpenJij)
- my own GPU annealers (PyTorch)
- a GPU simulator of a D-Wave quantum annealer
- the real D-Wave quantum annealer through D-Wave Leap

The aim is to see how well quantum and quantum-inspired annealers handle a
constrained clustering problem, and what the QUBO formulation itself
(penalty weights, temperature, problem size) does to the results.

![Clusters found by the GPU annealer](clusters.png)

---

## The problem

We have `N` random 2-D points in the unit square and `K` fixed centroids.
Each point must be assigned to exactly one centroid, and every centroid must
get the same number of points, `M = N / K` ("balanced"). Among all such
assignments we want the one with the smallest total squared distance between
the points and their centroids.

The centroids are fixed, so this is the **assignment step** of balanced
k-means. A full k-means loop would move the centroids and repeat.

## QUBO formulation

One binary variable per (point, cluster) pair:

$$x_{i,c} = 1 \iff \text{point } i \text{ is in cluster } c, \qquad i = 1..N,\; c = 1..K$$

which gives `N × K` variables (280 points and 4 clusters → 1120 variables).

The energy to minimize is the total distance plus two penalty terms:

$$E(x) = \sum_{i,c} D_{i,c}\,x_{i,c} \;+\; P_1 \sum_i \Big(\sum_c x_{i,c} - 1\Big)^2 \;+\; P_2 \sum_c \Big(\sum_i x_{i,c} - M\Big)^2$$

- $D_{i,c}$ is the squared distance from point $i$ to centroid $c$.
- The **$P_1$ term (one-hot)** is zero only when every point is in exactly one cluster.
- The **$P_2$ term (balance)** is zero only when every cluster has exactly $M$ points.

Expanding the squares (using $x^2 = x$) gives the QUBO coefficients used in
`code.py`:

| Term | Coefficient |
|---|---|
| Linear, $x_{i,c}$ | $D_{i,c} - P_1 + P_2\,(1 - 2M)$ |
| Same point, different clusters, $x_{i,c}\,x_{i,d}$ | $2P_1$ |
| Same cluster, different points, $x_{i,c}\,x_{j,c}$ | $2P_2$ |

Each variable is coupled to `N + K − 2` others, which matters for the
quantum hardware (see *D-Wave limits* below).

**Choosing the penalties.** Breaking a rule saves at most one maximum distance
but costs at least $2P$. So any $P > 0.5 \cdot \max D$ already makes the
lowest-energy state a valid clustering. Larger penalties make the energy
landscape steeper and harder for an annealer to search.

---

## How the project developed

1. **`code.py`, the starting point.** It builds the QUBO above as a
   dictionary and solves it. It first used classical simulated annealing
   (`dimod.SimulatedAnnealingSampler`), which needed an extra 10× weight on
   the distances to give sensible clusters. It was then switched to
   **OpenJij's simulated quantum annealing (`SQASampler`)**.
2. **Making it faster.** OpenJij runs on the CPU, so I wrote GPU versions in
   PyTorch, ending with `code_gpu.py`.
3. **Mimicking OpenJij on the GPU.** `code_sqa_gpu.py` does the same
   algorithm as OpenJij (single-bit flips on the full QUBO with Trotter
   slices), but runs thousands of anneals in parallel.
4. **Real quantum hardware.** `code_dwave.py` sends the same QUBO to a
   D-Wave quantum annealer through Leap. `code_qpu_sim.py` simulates what
   the QPU does, so settings can be tested without spending QPU time.

---

## Scripts

| File | What it does | Runs on | Good for |
|---|---|---|---|
| `code.py` | Builds the QUBO and solves it with OpenJij `SQASampler` | CPU | The original reference |
| `code_gpu.py` | Fast annealer: starts from a balanced assignment and only swaps pairs of points, many swaps at once. Prints the exact optimum and draws the clusters. Splits reads into batches if GPU memory runs out. | GPU | Large problems (tested up to tens of thousands of points), best answers |
| `code_sqa_gpu.py` | OpenJij-style simulated quantum annealing: single-bit flips on the full QUBO, Trotter slices, transverse-field schedule. Uses CUDA Graphs. Draws the clusters and marks invalid points. | GPU | Fair comparison with OpenJij and the QPU (20–300 points) |
| `code_qpu_sim.py` | Simulates a D-Wave QPU run: QUBO→Ising, embedding into the Zephyr/Pegasus qubit graph, auto-scaling, control-error noise, annealing at the QPU temperature, chain-break read-out | GPU | Predicting real QPU results (20–40 points) |
| `code_dwave.py` | Real D-Wave run. `MODE = "qpu"`: the QUBO directly on the quantum annealer. `MODE = "hybrid"`: Leap's hybrid solver with the rules as hard constraints. | D-Wave Leap | Real quantum hardware |
| `code_gpu_v2.py`, `code_gpu_old.py` | Earlier GPU versions, kept for reference. v2 relies on the balance penalty instead of starting balanced. | GPU | Comparison only |

### Why `code_gpu.py` and `code_sqa_gpu.py` behave so differently

- **`code_gpu.py` only searches valid assignments.** It starts balanced and
  only swaps points between clusters, so the penalties never come into play.
  Swaps of different point pairs don't affect each other, so all `N/2` swaps
  can be tried at once on the GPU. It is a classical, problem-specific
  annealer, not a QUBO solver.
- **`code_sqa_gpu.py` works on the raw QUBO,** like OpenJij and the QPU.
  The penalties are what keep the answer valid. Only bits that share neither
  a point nor a cluster can be flipped at the same time, so each sweep needs
  `N` steps one after another.

---

## Setup

Python **3.12** is used, because OpenJij has no prebuilt Windows packages for
Python 3.15. The virtual environment lives one folder up (`..\.venv`) and is
not part of the repository.

```powershell
py -3.12 -m venv ..\.venv
..\.venv\Scripts\python.exe -m pip install numpy scipy matplotlib openjij dimod
..\.venv\Scripts\python.exe -m pip install dwave-ocean-sdk
```

PyTorch must be the **CUDA build** for the GPU scripts. Get the install
command for your CUDA version from
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/).
It looks like:

```powershell
..\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cuXXX
```

For the real D-Wave runs, connect your Leap account once. The token is
stored in your user settings, never in this repository:

```powershell
..\.venv\Scripts\dwave setup --auth
..\.venv\Scripts\dwave ping
```

## Running

From this folder:

```powershell
..\.venv\Scripts\python.exe code_gpu.py
..\.venv\Scripts\python.exe code_sqa_gpu.py
..\.venv\Scripts\python.exe code_qpu_sim.py
..\.venv\Scripts\python.exe code_dwave.py
```

Settings such as `N_POINTS`, `NUM_READS`, `NUM_SWEEPS`, `BETA`, `TROTTER`
and `PENALTY` are at the top of each script. `N_POINTS` must be divisible
by the number of centroids. Use the same `SEED` and `N_POINTS` in different
scripts to solve exactly the same data.

`code_gpu.py` and `code_sqa_gpu.py` print the **exact optimum** for problems
up to 5,000 points (`scipy.optimize.linear_sum_assignment`), so every
annealer can be compared against the true best answer.

---

## Results so far

These come from test runs during development (small numbers of reads), not
from a full benchmark.

### Penalty weight and temperature matter more than the algorithm

OpenJij-style SQA (`code_sqa_gpu.py`), 280 points, 4 clusters, 16 reads.
The exact optimum is 13.15.

| β | Trotter | Penalty | Sweeps | Valid reads | Best total distance |
|---|---|---|---|---|---|
| 5 (OpenJij default) | 4 | 1.2 | 1000 | 15 / 16 | 39.1 |
| 20 | 4 | 1.2 | 1000 | 0 / 16 | – |
| 20 | 4 | 0.6 | 1000 | 16 / 16 | 16.3 |
| 30 | 8 | 0.6 | 1000 | 16 / 16 | 14.7 |
| 30 | 8 | 0.6 | 3000 | 16 / 16 | 14.2 |

- **With OpenJij's defaults the answers are about 3× the optimum.** At β = 5
  the distance differences (about 0.01–0.1) are lost in thermal noise, and
  the large penalties dominate.
- **Raising β alone makes it worse.** With penalty 1.2 the annealer freezes
  before it even finds a valid clustering.
- **Lowering the penalty to 0.6 and raising β gets within about 8% of the
  optimum.**

### The problem-specific GPU annealer

`code_gpu.py`, 300 sweeps:

| Points | Reads | Result |
|---|---|---|
| 280 | 256 | exact optimum |
| 2,800 | 64 | within 0.5% of the optimum |

### D-Wave limits

- **Every variable is coupled to `N + K − 2` others.** On the QPU's sparse
  qubit graph, each variable becomes a chain of several qubits. 28 points ×
  4 clusters (112 variables) embedded into **731 qubits, with chains up to 10
  qubits long** on the Zephyr (Advantage2) graph.
- **Practical limit:** roughly `N × K ≈ 150–200` variables, about 40 points
  with 4 clusters. For larger problems use `MODE = "hybrid"` in
  `code_dwave.py`.
- **Simulator prediction:** at the QPU's temperature (15.8 mK) and with
  penalty 1.2, `code_qpu_sim.py` gave **no valid reads** for 28 points
  without embedding. The QPU squeezes the whole problem into a fixed energy
  range, so the large penalties leave little room for the distances.
  Smaller penalties should help here too.

### Baseline

With fixed centroids, balanced assignment is a linear assignment problem.
A classical exact algorithm (the Hungarian method) solves it in polynomial
time. The annealers are therefore compared against the true optimum, and
this problem is a test case for how annealers deal with constraints, not a
case where they are expected to beat classical methods.

---

## Next steps

- Run `code_dwave.py` on the real QPU at 20–40 points with penalty 0.6 and
  compare it with `code_qpu_sim.py` and `code_sqa_gpu.py` on the same `SEED`.
- Use the real QPU results to calibrate the simulator's temperature and
  noise settings.
- Add the centroid update step to get full balanced k-means.

---

*Author: Furkan Gönen*
