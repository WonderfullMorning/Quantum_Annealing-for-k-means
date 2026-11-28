"""
OpenJij-style simulated quantum annealing (SQA) on the GPU, for the same
balanced k-means QUBO as code.py.

Works like openjij.SQASampler:
  * Hamiltonian  H(s) = s * H_p + Gamma * (1 - s) * sum_i sigma_i^x
    with s going linearly from 0 to 1 over the sweeps
  * path-integral Monte Carlo with TROTTER coupled copies (slices) of the spins
  * single-bit flips with the Metropolis rule on the FULL QUBO, so the one-hot
    (P1) and balance (P2) penalties are what keeps the answer valid
  * same defaults: BETA = 5.0, GAMMA = 1.0, TROTTER = 4, NUM_SWEEPS = 1000

GPU part:
  Bits that don't touch each other (different point AND different cluster)
  can be flipped at the same time exactly. One "step" flips K such bits in
  every slice of every read at once, and N steps make a full sweep.
  Each step is ~20 small GPU operations, so a sweep is recorded once as a
  CUDA Graph and replayed, which removes most of the Python overhead.
  Many reads cost almost nothing extra - that's where the GPU wins.
"""
import math
import time

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Settings (OpenJij defaults where they exist)
# ---------------------------------------------------------------------------
N_POINTS = 280          # must be divisible by number of centroids
NUM_READS = 1024        # independent anneals, all run in parallel
NUM_SWEEPS = 1000       # OpenJij default 1000
TROTTER = 8             # OpenJij default 4 (must be even here)
BETA = 30.0             # OpenJij default 5.0 (inverse temperature) - see note below
GAMMA = 1.0             # OpenJij default 1.0 (transverse field strength)
PENALTY = 0.6           # P1 = P2 = PENALTY * max distance. code.py uses 1.2.
# Note on BETA and PENALTY:
#   * Any PENALTY above 0.5 still makes the best QUBO answer a valid one:
#     breaking a rule saves at most one max distance but costs at least 2 * P.
#     Larger penalties only make the landscape steeper and harder to search.
#   * Distances differ by ~0.01-0.1, so at BETA = 5 they are drowned out by
#     thermal noise; the annealer only "sees" the penalties.
#   With OpenJij's defaults (BETA 5, TROTTER 4, PENALTY 1.2) on 280 points the
#   best read was ~3x the exact optimum; with these values it was within ~10%.
SEED = None
USE_CUDA_GRAPH = True   # set False if you see a CUDA Graph error
PLOT = True             # show and save a picture of the clusters (needs matplotlib)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
if SEED is not None:
    torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Data and QUBO (same as code.py)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
data_points = rng.random((N_POINTS, 2))
centroids = np.array([
    [0.8, 0.2],
    [0.2, 0.2],
    [0.2, 0.8],
    [0.8, 0.8]])

N, K = len(data_points), len(centroids)
assert N % K == 0, "N_POINTS must be divisible by the number of centroids"
assert TROTTER % 2 == 0, "TROTTER must be even"
M = N // K
T = TROTTER
Dis = ((data_points[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
P1 = PENALTY * Dis.max()
P2 = PENALTY * Dis.max()

# QUBO, bit x[i, c] = point i is in cluster c:
#   linear  d[i, c] = Dis[i, c] - P1 + P2 * (1 - 2M)
#   2*P1 between bits of the same point, 2*P2 between bits of the same cluster
# Energy change for flipping x[i, c]:
#   dE = (1 - 2x) * (d[i, c] + 2*P1*(row_i - x) + 2*P2*(col_c - x))
# where row_i = bits set for point i, col_c = bits set for cluster c.
# E + offset = total distance + P1*sum(row_i - 1)^2 + P2*sum(col_c - M)^2
d = Dis - P1 + P2 * (1 - 2 * M)
offset = P1 * N + P2 * K * M ** 2


# ---------------------------------------------------------------------------
# SQA
# Path-integral action, per slice t:  (BETA / T) * s * E(x_t)
# Coupling between neighbouring slices: J_perp = -1/2 * ln tanh(BETA*GAMMA*(1-s)/T)
# Flipping bit b in slice t (sigma = 2x - 1) changes the action by
#   dS = (BETA*s/T) * dE  +  2*J_perp * sigma_t * (sigma_{t-1} + sigma_{t+1})
# ---------------------------------------------------------------------------
def run_sqa():
    R = NUM_READS
    dt = torch.float32
    tI = torch.arange(T, device=device)[:, None]            # (T, 1)
    cI = torch.arange(K, device=device)[None, :]            # (1, K)
    tmI, tpI = (tI - 1) % T, (tI + 1) % T

    # Step k flips, in slice t, bits (point (k + t%2 - c) mod N, cluster c).
    # Within a slice these are K different points and K different clusters;
    # neighbouring slices use the next colour, so nothing in a step interacts.
    k_ar = torch.arange(N, device=device)[:, None, None]
    P = (k_ar + (tI % 2)[None] - cI[None]) % N               # (N, T, K)
    D = torch.as_tensor(d, dtype=dt, device=device)[P, cI[None].expand(N, T, K)]

    X = torch.zeros(R, T, N, K, dtype=dt, device=device)    # bits, 0/1
    ROW = torch.zeros(R, T, N, dtype=dt, device=device)
    COL = torch.zeros(R, T, K, dtype=dt, device=device)
    c1 = torch.zeros((), device=device)                      # -BETA*s/T
    c2 = torch.zeros((), device=device)                      # 4*J_perp
    c3 = torch.zeros((), device=device)                      # -4*J_perp

    def reset_state():
        X.copy_((torch.rand(R, T, N, K, device=device) < 0.5).to(dt))
        ROW.copy_(X.sum(3))
        COL.copy_(X.sum(2))

    def set_schedule(k):
        s = (k + 0.5) / NUM_SWEEPS
        x = max(BETA * GAMMA * (1 - s) / T, 1e-12)
        j_perp = -0.5 * math.log(math.tanh(x))
        c1.fill_(-BETA * s / T)
        c2.fill_(4 * j_perp)
        c3.fill_(-4 * j_perp)

    def sweep():
        for k in range(N):
            Pk = P[k]                                        # (T, K)
            xb = X[:, tI, Pk, cI]                            # (R, T, K)
            nb = X[:, tmI, Pk, cI] + X[:, tpI, Pk, cI]       # same bits, slices t-1, t+1
            rows = ROW[:, tI, Pk]                            # (R, T, K)
            field = D[k] + rows * (2 * P1) + COL * (2 * P2) - xb * (2 * (P1 + P2))
            sig = xb * 2 - 1
            dS = sig * (nb * c2 + field * c1 + c3)           # = (BETA s/T) dE + Trotter term
            flip = (dS < torch.empty_like(dS).exponential_()).to(dt)   # Metropolis
            delta = -flip * sig                              # +1: 0->1, -1: 1->0
            X[:, tI, Pk, cI] = xb + delta
            ROW[:, tI, Pk] = rows + delta
            COL.add_(delta)

    reset_state()
    graph = None
    if USE_CUDA_GRAPH and device.type == "cuda":
        try:
            set_schedule(0)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):                    # warm-up, required before capture
                for _ in range(2):
                    sweep()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                sweep()
            reset_state()                                    # undo the warm-up sweeps
            print("Using CUDA Graph")
        except Exception as e:
            print(f"CUDA Graph failed ({type(e).__name__}: {e}); running without it")
            graph = None
            torch.cuda.synchronize()
            reset_state()

    t0 = time.perf_counter()
    for k in range(NUM_SWEEPS):
        set_schedule(k)
        if graph is not None:
            graph.replay()
        else:
            sweep()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    # Energy of every slice; keep the best slice of each read
    rowv, colv = X.sum(3), X.sum(2)
    dist = (X * torch.as_tensor(Dis, dtype=dt, device=device)).sum((2, 3))
    E = dist + P1 * ((rowv - 1) ** 2).sum(2) + P2 * ((colv - M) ** 2).sum(2)   # = QUBO + offset
    best_slice = E.argmin(1)
    reads = X[torch.arange(R, device=device), best_slice]   # (R, N, K)
    E_best = E[torch.arange(R, device=device), best_slice]
    return reads.cpu().numpy().astype(int), E_best.cpu().numpy(), elapsed


reads, energies, elapsed = run_sqa()
print(f"SQA took {elapsed:.1f} s ({NUM_READS} reads x {NUM_SWEEPS} sweeps x {T} slices, "
      f"{N * K} bits, {1000 * elapsed / NUM_SWEEPS:.1f} ms per sweep)")

valid = (reads.sum(2) == 1).all(1) & (reads.sum(1) == M).all(1)
one_hot_ok = (reads.sum(2) == 1).mean()
print(f"Valid reads: {valid.sum()} / {len(valid)} ({valid.mean():.1%})  |  "
      f"points with exactly one cluster: {one_hot_ok:.1%}")

order = np.argsort(energies)
best = reads[order[0]]
print(f"Best QUBO energy + offset: {energies[order[0]]:.4f}")
if valid.any():
    vbest = reads[order[valid[order]][0]]
    print(f"Best valid read, total distance: {Dis[vbest.astype(bool)].sum():.4f}")
    best = vbest
optimum = None
try:
    from scipy.optimize import linear_sum_assignment
    cost = np.repeat(Dis, M, axis=1)
    r, c = linear_sum_assignment(cost)
    optimum = cost[r, c].sum()
    print(f"Exact optimum (for reference): {optimum:.4f}")
except ImportError:
    pass

for c in range(K):
    print(f"Cluster {c}: {', '.join(f'P{i}' for i in np.flatnonzero(best[:, c]))}")
bad = np.flatnonzero(best.sum(1) != 1)
if len(bad):
    print(f"\nWarning: {len(bad)} points not in exactly one cluster: {bad.tolist()}")
print(f"\nPoints per cluster: {dict(enumerate(best.sum(0).tolist()))} (target {M} each)")


# ---------------------------------------------------------------------------
# Plot: one panel per cluster, same style as code_gpu.py. Points in the panel's
# cluster are blue, other points light gray. SQA can return points that are in
# no cluster or in several: those get a black ring in every panel.
# ---------------------------------------------------------------------------
def plot_clusters(points, x, centers, total, optimum, path="clusters_sqa.png"):
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis_c = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    blue, other = "#257de0", "#d6d6d6"
    n_pts, n_cl = len(points), len(centers)
    size = float(np.clip(9000 / n_pts, 1.5, 40))
    alpha = 1.0 if n_pts <= 2000 else 0.5
    broken = x.sum(1) != 1

    cols = 2 if n_cl <= 4 else 4
    rows = int(np.ceil(n_cl / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for c, ax in enumerate(axes):
        if c >= n_cl:
            ax.axis("off")
            continue
        mine = x[:, c] == 1
        ax.scatter(points[~mine, 0], points[~mine, 1], s=size, c=other,
                   linewidths=0, alpha=alpha, zorder=1)
        ax.scatter(points[mine, 0], points[mine, 1], s=size, c=blue,
                   linewidths=0, alpha=alpha, zorder=2)
        if broken.any():
            ax.scatter(points[broken, 0], points[broken, 1], s=size * 3, facecolors="none",
                       edgecolors=ink, linewidths=1.2, zorder=3)
        ax.scatter(np.delete(centers, c, 0)[:, 0], np.delete(centers, c, 0)[:, 1],
                   s=60, marker="X", c=axis_c, edgecolors="white", linewidths=1.5, zorder=4)
        ax.scatter(centers[c, 0], centers[c, 1], s=140, marker="X", c=ink,
                   edgecolors="white", linewidths=2, zorder=5)
        ax.set_title(f"Cluster {c}: {mine.sum()} points (target {n_pts // n_cl})",
                     color=ink, fontsize=12, loc="left")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink2, labelsize=9)
        for side in ax.spines.values():
            side.set_color(axis_c)
    for ax in axes[-cols:]:
        ax.set_xlabel("x", color=ink2)
    for ax in axes[::cols]:
        ax.set_ylabel("y", color=ink2)

    sub = f"Total distance {total:.3f}" if not broken.any() else \
          f"{broken.sum()} points not in exactly one cluster"
    if optimum is not None:
        sub += f"  (exact optimum {optimum:.3f})"
    fig.suptitle(f"SQA balanced k-means, {n_pts} points, {n_cl} clusters\n{sub}",
                 color=ink, fontsize=13, x=0.06, ha="left")
    legend = "Blue: points in this cluster   Gray: other points   Black X: this centroid   Gray X: other centroids"
    if broken.any():
        legend += "   Black ring: point in no cluster or several"
    fig.text(0.06, 0.005, legend, color=ink2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"\nSaved plot to {path}")
    plt.show()


if PLOT:
    try:
        plot_clusters(data_points, best, centroids, Dis[best.astype(bool)].sum(), optimum)
    except ImportError:
        print("\nTo see the plot, install matplotlib:  .\\.venv\\Scripts\\python.exe -m pip install matplotlib")
