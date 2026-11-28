"""
Balanced k-means assignment on real D-Wave hardware via Leap.

MODE = "qpu"     -> your QUBO on the quantum annealer itself (DWaveSampler).
                    Uses QPU time from your Leap allocation. Keep N_POINTS small
                    (about 20-40): every variable couples to N+K-2 others, and
                    that has to be embedded into the QPU's sparse qubit graph.
MODE = "hybrid"  -> Leap hybrid CQM solver. Constraints are given directly
                    (no penalty weights to tune) and it handles thousands of
                    points. Uses hybrid solver time from your allocation.

Setup (once, inside your venv):
    pip install dwave-ocean-sdk
    dwave setup --auth        (or: dwave config create, and paste your API token)
    dwave ping                (checks that your token and solver access work)
"""
import numpy as np
import dimod

MODE = "qpu"            # "qpu" or "hybrid"
N_POINTS = 28           # must be divisible by number of centroids
NUM_READS = 1000        # QPU only: samples per call (max is solver-dependent)
ANNEALING_TIME = 20     # QPU only: microseconds per anneal
TIME_LIMIT = None       # hybrid only: seconds, None = solver's minimum
SEED = None

# ---------------------------------------------------------------------------
# Data (same problem as code.py / code_gpu.py)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
data_points = rng.random((N_POINTS, 2))

centroids = np.array([
    [0.8, 0.2],
    [0.2, 0.2],
    [0.2, 0.8],
    [0.8, 0.8]])

N, K = len(data_points), len(centroids)
M = N // K
Dis = ((data_points[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)


def build_bqm():
    """Same QUBO as before: distances + one-hot penalty + balance penalty."""
    P1 = 1.2 * Dis.max()
    P2 = 1.2 * Dis.max()
    bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
    for i in range(N):
        for c in range(K):
            bqm.add_linear((i, c), Dis[i, c] - P1 + P2 * (1 - 2 * M))
    for i in range(N):                      # one-hot: same point, different clusters
        for c in range(K):
            for d in range(c + 1, K):
                bqm.add_quadratic((i, c), (i, d), 2 * P1)
    for c in range(K):                      # balance: same cluster, different points
        for i in range(N):
            for j in range(i + 1, N):
                bqm.add_quadratic((i, c), (j, c), 2 * P2)
    bqm.offset = P1 * N + P2 * K * M ** 2   # perfect solution energy == total distance
    return bqm


def build_cqm():
    """Distances as the objective; the two rules as hard constraints."""
    x = {(i, c): dimod.Binary((i, c)) for i in range(N) for c in range(K)}
    cqm = dimod.ConstrainedQuadraticModel()
    cqm.set_objective(dimod.quicksum(Dis[i, c] * x[i, c] for i in range(N) for c in range(K)))
    for i in range(N):
        cqm.add_constraint(dimod.quicksum(x[i, c] for c in range(K)) == 1, label=f"one_hot_{i}")
    for c in range(K):
        cqm.add_constraint(dimod.quicksum(x[i, c] for i in range(N)) == M, label=f"balance_{c}")
    return cqm


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------
if MODE == "qpu":
    from dwave.system import DWaveSampler, EmbeddingComposite

    bqm = build_bqm()
    qpu = DWaveSampler()
    print(f"QPU: {qpu.solver.name}  |  {len(bqm.variables)} variables, "
          f"{len(bqm.quadratic)} couplings")
    sampler = EmbeddingComposite(qpu)
    sampleset = sampler.sample(
        bqm,
        num_reads=NUM_READS,
        annealing_time=ANNEALING_TIME,
        label=f"balanced-kmeans N={N} K={K}",
        return_embedding=True,
    )
    info = sampleset.info
    emb = info.get("embedding_context", {}).get("embedding", {})
    if emb:
        lengths = [len(chain) for chain in emb.values()]
        print(f"Embedding: {sum(lengths)} physical qubits, longest chain {max(lengths)}")
    if "chain_break_fraction" in sampleset.record.dtype.names:
        print(f"Mean chain break fraction: {sampleset.record.chain_break_fraction.mean():.3f}")
    timing = info.get("timing", {})
    if "qpu_access_time" in timing:
        print(f"QPU access time: {timing['qpu_access_time'] / 1000:.1f} ms")
    best = sampleset.first.sample

elif MODE == "hybrid":
    from dwave.system import LeapHybridCQMSampler

    cqm = build_cqm()
    sampler = LeapHybridCQMSampler()
    print(f"Hybrid solver: {sampler.solver.name}  |  {len(cqm.variables)} variables, "
          f"{len(cqm.constraints)} constraints")
    kwargs = {"label": f"balanced-kmeans CQM N={N} K={K}"}
    if TIME_LIMIT:
        kwargs["time_limit"] = TIME_LIMIT
    sampleset = sampler.sample_cqm(cqm, **kwargs)
    feasible = sampleset.filter(lambda row: row.is_feasible)
    print(f"Feasible solutions: {len(feasible)} of {len(sampleset)}")
    if len(feasible) == 0:
        raise SystemExit("No feasible solution returned - try a larger TIME_LIMIT.")
    best = feasible.first.sample
    timing = sampleset.info
    if "run_time" in timing:
        print(f"Run time: {timing['run_time'] / 1e6:.2f} s "
              f"(QPU part: {timing.get('qpu_access_time', 0) / 1000:.1f} ms)")

else:
    raise ValueError('MODE must be "qpu" or "hybrid"')

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
x = np.zeros((N, K), dtype=int)
for (i, c), v in best.items():
    x[int(i), int(c)] = int(round(v))

for c in range(K):
    pts = [f"P{i}" for i in np.flatnonzero(x[:, c])]
    print(f"Cluster {c}: {', '.join(pts)}")

bad = np.flatnonzero(x.sum(1) != 1)
if len(bad):
    print(f"\nWarning: {len(bad)} points not in exactly one cluster: {bad.tolist()}")
print(f"\nPoints per cluster: {dict(enumerate(x.sum(0).tolist()))} (target {M} each)")
if not len(bad):
    print(f"Total distance: {Dis[x.astype(bool)].sum():.4f}")
