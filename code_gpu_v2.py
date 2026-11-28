import time
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_POINTS = 280       # must be divisible by number of centroids for balance
NUM_READS = 4096        # parallel anneals (replicas) on the GPU - each step is O(NUM_READS), so this is cheap to raise
NUM_SWEEPS = 300        # one sweep = N move + N swap attempts per replica
T_START, T_END = None, None   # None = pick automatically from the QUBO scale
SEED = None

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
data_points = rng.random((N_POINTS, 2))  # each point is (x, y)

centroids = np.array([
    [0.8, 0.2],
    [0.2, 0.2],
    [0.2, 0.8],
    [0.8, 0.8]])

N, K = len(data_points), len(centroids)
M = N // K                      # points per cluster
n = N * K                       # number of binary variables, index v = i*K + c

# Squared distances, shape (N, K) - no Python loops
Dis = ((data_points[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)

P1 = 1.2 * Dis.max()            # one-hot penalty (each point in exactly 1 cluster)
P2 = 1.2 * Dis.max()            # balance penalty (each cluster has M points)

# ---------------------------------------------------------------------------
# QUBO
#   E(x) = sum_v d_v x_v + sum_{u<v} Q_uv x_u x_v,   v = i*K + c
#   Q_uv = 2*P1 if u, v are the same point (different clusters)
#   Q_uv = 2*P2 if u, v are the same cluster (different points)
#   Q_uv = 0    otherwise
# The coupling has this simple structure, so the annealer never builds the
# full n x n matrix: it computes the few entries it needs on the fly. That
# keeps each step O(NUM_READS) instead of O(NUM_READS * n) and removes the
# memory limit.
# ---------------------------------------------------------------------------
d = (Dis - P1 + P2 * (1 - 2 * M)).reshape(-1)

# Constant offset so that a perfect solution's energy == its total distance
offset = P1 * N + P2 * K * M ** 2


# ---------------------------------------------------------------------------
# Simulated annealing on the GPU
# Plain single-bit flips get stuck on this QUBO: moving a point to another
# cluster needs 2 flips and the half-way state costs ~P1, so at low
# temperature nothing moves. Instead every step proposes a move that changes
# several bits at once, and accepts it with the usual Metropolis rule using
# the exact QUBO energy change:
#   - "move": point i leaves cluster a and joins cluster b  (2 bits)
#   - "swap": points i and j exchange clusters               (4 bits)
# States stay one-hot (each point in one cluster), so a replica is stored as
# assign[r, i] = cluster of point i, plus counts[r, c] = points in cluster c.
# ---------------------------------------------------------------------------
def anneal(num_reads, num_sweeps, t_start=None, t_end=None):
    dt = torch.float32
    R = num_reads
    rows = torch.arange(R, device=device)
    d_t = torch.as_tensor(d, dtype=dt, device=device)

    t_start = t_start or 1.0 * P1
    t_end = t_end or 1e-3 * float(Dis.max())
    betas = 1.0 / torch.logspace(np.log10(t_start), np.log10(t_end), num_sweeps, device=device)

    assign = torch.randint(0, K, (R, N), device=device)        # random, not balanced yet
    counts = torch.zeros(R, K, dtype=dt, device=device)
    counts.scatter_add_(1, assign, torch.ones(R, N, dtype=dt, device=device))

    def field(p, c):
        # (J x)_v for bit v = (point p, cluster c), from the current state
        xv = (assign[rows[:, None], p] == c).to(dt)
        return 2 * P1 * (1 - xv) + 2 * P2 * (counts[rows[:, None], c] - xv)

    def coupling(p, c):
        # J between every pair of the m bits, shape (R, m, m)
        same_p = p[:, :, None] == p[:, None, :]
        same_c = c[:, :, None] == c[:, None, :]
        return (2 * P1 * (same_p & ~same_c) + 2 * P2 * (same_c & ~same_p)).to(dt)

    def delta_energy(p, c, ch):
        lin = (ch * (d_t[p * K + c] + field(p, c))).sum(1)
        pair = 0.5 * (ch[:, :, None] * ch[:, None, :] * coupling(p, c)).sum((1, 2))
        return lin + pair

    ch_move = torch.tensor([-1.0, 1.0], device=device).expand(R, 2)
    ch_swap = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device).expand(R, 4)

    for s in range(num_sweeps):
        beta = betas[s]
        for _ in range(N):
            # move: point i from cluster a to cluster b
            i = torch.randint(0, N, (R,), device=device)
            a = assign[rows, i]
            b = torch.randint(0, K, (R,), device=device)
            dE = delta_energy(torch.stack([i, i], 1), torch.stack([a, b], 1), ch_move)
            acc = (a != b) & ((dE <= 0) | (torch.rand(R, device=device) < torch.exp(-beta * dE)))
            assign[rows, i] = torch.where(acc, b, a)
            accf = acc.to(dt)
            counts[rows, a] -= accf
            counts[rows, b] += accf

            # swap: points i and j exchange clusters
            i = torch.randint(0, N, (R,), device=device)
            j = torch.randint(0, N, (R,), device=device)
            ai, aj = assign[rows, i], assign[rows, j]
            dE = delta_energy(torch.stack([i, i, j, j], 1), torch.stack([ai, aj, aj, ai], 1), ch_swap)
            acc = (ai != aj) & ((dE <= 0) | (torch.rand(R, device=device) < torch.exp(-beta * dE)))
            assign[rows, i] = torch.where(acc, aj, ai)
            assign[rows, j] = torch.where(acc, ai, aj)

    # QUBO energy of a one-hot state: sum of d for chosen bits + same-cluster pairs
    energies = d_t.reshape(N, K).gather(1, assign.T).T.sum(1) + P2 * (counts * (counts - 1)).sum(1)
    return assign, energies


t0 = time.perf_counter()
assign, energies = anneal(NUM_READS, NUM_SWEEPS, T_START, T_END)
if device.type == "cuda":
    torch.cuda.synchronize()
print(f"Annealing took {time.perf_counter() - t0:.1f} s "
      f"({NUM_READS} reads x {NUM_SWEEPS} sweeps, {n} variables)")

best = int(torch.argmin(energies))
best_assign = assign[best].cpu().numpy()
best_x = np.zeros((N, K), dtype=int)
best_x[np.arange(N), best_assign] = 1
print(f"Best energy (+offset = total distance if valid): {float(energies[best]) + offset:.4f}")
print(f"Total distance of best solution: {Dis[np.arange(N), best_assign].sum():.4f}")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
for c in range(K):
    pts = [f"P{i}" for i in np.flatnonzero(best_x[:, c])]
    print(f"Cluster {c}: {', '.join(pts)}")

print(f"\nPoints per cluster: {dict(enumerate(best_x.sum(0).tolist()))} (target {M} each)")
