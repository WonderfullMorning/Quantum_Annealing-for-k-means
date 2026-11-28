import time
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_POINTS = 280          # must be divisible by number of centroids for balance
NUM_READS = 4096        # parallel anneals (replicas) on the GPU - cheap to raise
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
# QUBO, built with NumPy instead of 4 nested loops
#   E(x) = sum_v d_v x_v + sum_{u<v} Q_uv x_u x_v
#   J is the symmetric off-diagonal coupling matrix (J_uv = Q_uv for u<v)
# ---------------------------------------------------------------------------
d = (Dis - P1 + P2 * (1 - 2 * M)).reshape(-1)

same_point = np.kron(np.eye(N), np.ones((K, K)) - np.eye(K))     # i == j, c != d
same_cluster = np.kron(np.ones((N, N)) - np.eye(N), np.eye(K))   # i != j, c == d
J = 2 * P1 * same_point + 2 * P2 * same_cluster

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
# All replicas run in parallel; a local field f = x @ J keeps each step cheap.
# ---------------------------------------------------------------------------
def anneal(d_np, J_np, num_reads, num_sweeps, t_start=None, t_end=None):
    dt = torch.float32
    d_t = torch.as_tensor(d_np, dtype=dt, device=device)
    J_t = torch.as_tensor(J_np, dtype=dt, device=device)
    R = num_reads
    rows = torch.arange(R, device=device)

    t_start = t_start or 1.0 * P1
    t_end = t_end or 1e-3 * float(Dis.max())
    betas = 1.0 / torch.logspace(np.log10(t_start), np.log10(t_end), num_sweeps, device=device)

    # Random start: every point in one random cluster (not balanced yet)
    assign = torch.randint(0, K, (R, N), device=device)
    x = torch.zeros(R, n, dtype=dt, device=device)
    x[rows[:, None], torch.arange(N, device=device)[None, :] * K + assign] = 1
    field = x @ J_t

    def try_flips(S, ch, valid, beta, u):
        # S: (R, m) bit indices, ch: (R, m) changes (+1/-1), valid: (R,) bool
        lin = (ch * (d_t[S] + field[rows[:, None], S])).sum(1)
        Jsub = J_t[S[:, :, None], S[:, None, :]]
        pair = 0.5 * (ch[:, :, None] * ch[:, None, :] * Jsub).sum((1, 2))
        delta = lin + pair
        acc = valid & ((delta <= 0) | (u < torch.exp(-beta * delta)))
        c = ch * acc[:, None].to(dt)
        x[rows[:, None], S] += c
        field.add_((c[:, :, None] * J_t[S]).sum(1))
        return acc

    for s in range(num_sweeps):
        beta = betas[s]
        for _ in range(N):
            # move: point i from cluster a to cluster b
            i = torch.randint(0, N, (R,), device=device)
            a = assign[rows, i]
            b = torch.randint(0, K, (R,), device=device)
            S = torch.stack([i * K + a, i * K + b], 1)
            ch = torch.tensor([-1.0, 1.0], device=device).expand(R, 2)
            acc = try_flips(S, ch, a != b, beta, torch.rand(R, device=device))
            assign[rows, i] = torch.where(acc, b, a)

            # swap: points i and j exchange clusters
            i = torch.randint(0, N, (R,), device=device)
            j = torch.randint(0, N, (R,), device=device)
            ai, aj = assign[rows, i], assign[rows, j]
            S = torch.stack([i * K + ai, i * K + aj, j * K + aj, j * K + ai], 1)
            ch = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device).expand(R, 4)
            acc = try_flips(S, ch, ai != aj, beta, torch.rand(R, device=device))
            assign[rows, i] = torch.where(acc, aj, ai)
            assign[rows, j] = torch.where(acc, ai, aj)

    energies = x @ d_t + 0.5 * ((x @ J_t) * x).sum(1)
    return x, energies


t0 = time.perf_counter()
x, energies = anneal(d, J, NUM_READS, NUM_SWEEPS, T_START, T_END)
if device.type == "cuda":
    torch.cuda.synchronize()
print(f"Annealing took {time.perf_counter() - t0:.1f} s "
      f"({NUM_READS} reads x {NUM_SWEEPS} sweeps, {n} variables)")

best = int(torch.argmin(energies))
best_x = x[best].cpu().numpy().reshape(N, K).astype(int)
print(f"Best energy (+offset = total distance if valid): {float(energies[best]) + offset:.4f}")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
for c in range(K):
    pts = [f"P{i}" for i in np.flatnonzero(best_x[:, c])]
    print(f"Cluster {c}: {', '.join(pts)}")

per_point = best_x.sum(1)
bad = np.flatnonzero(per_point != 1)
if len(bad):
    print(f"\nWarning: {len(bad)} points not in exactly one cluster: {bad.tolist()}")

print(f"\nPoints per cluster: {dict(enumerate(best_x.sum(0).tolist()))} (target {M} each)")
