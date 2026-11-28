import time
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_POINTS = 280          # must be divisible by number of centroids for balance
NUM_READS = 4096        # parallel anneals (replicas) on the GPU - cheap to raise
NUM_SWEEPS = 300        # one sweep = 2 rounds; every point is proposed for a swap twice
T_START, T_END = None, None   # None = pick automatically from the QUBO scale
SEED = None
PLOT = True             # show and save a picture of the clusters (needs matplotlib)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
if SEED is not None:
    torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
data_points = rng.random((N_POINTS, 2))  # each point is (x, y)

centroids = np.array([
    [0.8, 0.2],
    [0.2, 0.2],
    [0.2, 0.8],
    [0.8, 0.8],
    [0.3415, 0.6993],
    [0.5672, 0.3762],
    [0.9235, 0.2356],
    [0.7215, 0.7328]])

N, K = len(data_points), len(centroids)
assert N % K == 0, "N_POINTS must be divisible by the number of centroids"
M = N // K                      # points per cluster
n = N * K                       # number of binary variables, index v = i*K + c

# Squared distances, shape (N, K)
Dis = ((data_points[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)

P1 = 1.2 * Dis.max()            # one-hot penalty (each point in exactly 1 cluster)
P2 = 1.2 * Dis.max()            # balance penalty (each cluster has M points)

# ---------------------------------------------------------------------------
# QUBO (same as code.py)
#   E(x) = sum_v d_v x_v + sum_{u<v} Q_uv x_u x_v,   v = i*K + c
#   Q_uv = 2*P1 if u, v are the same point (different clusters)
#   Q_uv = 2*P2 if u, v are the same cluster (different points)
# For a state where every point is in one cluster, this is
#   E = sum_i d[i, a_i] + P2 * sum_c n_c (n_c - 1)
# and with the offset below, a valid balanced state has E + offset = total distance.
# ---------------------------------------------------------------------------
d = (Dis - P1 + P2 * (1 - 2 * M)).reshape(N, K)
offset = P1 * N + P2 * K * M ** 2


def qubo_energy(assign_row):
    counts = np.bincount(assign_row, minlength=K)
    return d[np.arange(N), assign_row].sum() + P2 * (counts * (counts - 1)).sum()


# ---------------------------------------------------------------------------
# Simulated annealing on the GPU
# Every replica starts from a random BALANCED assignment (M points per
# cluster). The only move is "points i and j swap clusters", which keeps
# every point in one cluster and every cluster at M points, so the state is
# always valid. Its QUBO energy change is just
#   dE = Dis[i, a_j] + Dis[j, a_i] - Dis[i, a_i] - Dis[j, a_j]
#
# Speed trick: swaps of DIFFERENT pairs of points don't affect each other's
# dE. So each round pairs up all N points at random and tries all N/2 swaps
# at once, for all replicas. That is exactly the same as trying them one
# after another, but it is one batch of GPU work instead of N/2 tiny ones.
# ---------------------------------------------------------------------------
def anneal(num_reads, num_sweeps, t_start=None, t_end=None, label=""):
    R, H = num_reads, N // 2
    Dis_t = torch.as_tensor(Dis, dtype=torch.float32, device=device)

    t_start = t_start or 1.0 * P1
    t_end = t_end or 1e-3 * float(Dis.max())
    temps = np.logspace(np.log10(t_start), np.log10(t_end), num_sweeps)

    # Random balanced start: each row is a shuffle of [0]*M + [1]*M + ...
    base = torch.arange(N, device=device) % K
    order = torch.argsort(torch.rand(R, N, device=device), dim=1)
    assign = base[order]                                   # (R, N)
    del order

    accepted = torch.zeros((), device=device)
    t_batch = time.perf_counter()
    for s in range(num_sweeps):
        beta = float(1.0 / temps[s])
        for _ in range(2):                                 # 2 rounds per sweep
            perm = torch.argsort(torch.rand(N, device=device))
            i, j = perm[:H], perm[H:2 * H]                 # N/2 disjoint pairs
            ai, aj = assign[:, i], assign[:, j]            # (R, H)
            dE = Dis_t[i, aj] + Dis_t[j, ai] - Dis_t[i, ai] - Dis_t[j, aj]
            acc = (ai != aj) & (torch.rand(R, H, device=device) < torch.exp(-beta * dE))
            assign[:, i] = torch.where(acc, aj, ai)
            assign[:, j] = torch.where(acc, ai, aj)
            if s == num_sweeps - 1:
                accepted += acc.float().mean()
        if (s + 1) % max(1, num_sweeps // 5) == 0:         # progress, about every 20%
            if device.type == "cuda":
                torch.cuda.synchronize()
            print(f"  {label}sweep {s + 1}/{num_sweeps}  ({time.perf_counter() - t_batch:.1f} s)")

    dist = Dis_t[torch.arange(N, device=device)[None, :], assign].sum(1)
    best = int(torch.argmin(dist))
    return assign[best].cpu().numpy(), dist.cpu().numpy(), float(accepted) / 2


# ---------------------------------------------------------------------------
# GPU memory: every read keeps all N assignments plus temporary copies, about
# BYTES_PER_POINT bytes per point per read. If NUM_READS * N doesn't fit,
# the reads run in batches. (On Windows the driver doesn't stop with an
# out-of-memory error - it quietly moves data to normal RAM, which makes the
# GPU crawl and look like it never finishes.)
# ---------------------------------------------------------------------------
BYTES_PER_POINT = 48
MEMORY_FRACTION = 0.6       # use at most this share of the free GPU memory


def pick_batch_size():
    if device.type != "cuda":
        return NUM_READS
    free, total = torch.cuda.mem_get_info()
    fits = int(MEMORY_FRACTION * free // (BYTES_PER_POINT * N))
    print(f"GPU memory: {free / 2**30:.1f} GB free of {total / 2**30:.1f} GB; "
          f"about {fits} reads fit at once")
    if fits < 1:
        raise SystemExit("Not even one read fits in GPU memory - lower N_POINTS.")
    return min(NUM_READS, fits)


batch = pick_batch_size()
n_batches = int(np.ceil(NUM_READS / batch))
if n_batches > 1:
    print(f"Running {NUM_READS} reads in {n_batches} batches of up to {batch}")

t0 = time.perf_counter()
best_assign, best_dist, all_dist, last_acc = None, np.inf, [], 0.0
done = 0
for b in range(n_batches):
    r = min(batch, NUM_READS - done)
    label = f"batch {b + 1}/{n_batches}, " if n_batches > 1 else ""
    a_best, dist_b, acc_b = anneal(r, NUM_SWEEPS, T_START, T_END, label)
    all_dist.append(dist_b)
    last_acc += acc_b * r / NUM_READS
    if dist_b.min() < best_dist:
        best_dist, best_assign = dist_b.min(), a_best
    done += r
    if device.type == "cuda":
        torch.cuda.empty_cache()
all_dist = np.concatenate(all_dist)
elapsed = time.perf_counter() - t0
print(f"Annealing took {elapsed:.1f} s "
      f"({NUM_READS} reads x {NUM_SWEEPS} sweeps, {n} QUBO variables)")
print(f"Acceptance rate in the last sweep: {last_acc:.2%}")

counts = np.bincount(best_assign, minlength=K)
assert (counts == M).all(), "balance lost - this should never happen"

print(f"Best QUBO energy + offset: {qubo_energy(best_assign) + offset:.4f}")
print(f"Total distance of best solution: {Dis[np.arange(N), best_assign].sum():.4f}")
print(f"Spread over reads: best {all_dist.min():.4f}, median {np.median(all_dist):.4f}")

optimum = None
if N <= 5000:
    try:
        from scipy.optimize import linear_sum_assignment
        cost = np.repeat(Dis, M, axis=1)               # each centroid has M slots
        r, c = linear_sum_assignment(cost)
        optimum = cost[r, c].sum()
        print(f"Exact optimum (for reference): {optimum:.4f}")
    except ImportError:
        pass

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if N <= 400:
    for c in range(K):
        pts = [f"P{i}" for i in np.flatnonzero(best_assign == c)]
        print(f"Cluster {c}: {', '.join(pts)}")

print(f"\nPoints per cluster: {dict(enumerate(counts.tolist()))} (target {M} each)")


# ---------------------------------------------------------------------------
# Plot: one panel per cluster. The cluster's points are blue, every other
# point is light gray, so each panel shows where that cluster sits among the
# rest. (Four colours on one scatter plot are hard to tell apart, especially
# for colour-blind readers - separate panels avoid that.)
# ---------------------------------------------------------------------------
def plot_clusters(points, assign, centers, total, optimum, path="clusters.png"):
    import matplotlib.pyplot as plt

    ink, ink2, grid, axis_c = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    blue, other = "#257de0", "#d6d6d6"
    n_pts = len(points)
    size = float(np.clip(9000 / n_pts, 1.5, 40))      # marker area: big for few points
    alpha = 1.0 if n_pts <= 2000 else 0.5

    cols = 2 if len(centers) <= 4 else 4
    rows = int(np.ceil(len(centers) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for c, ax in enumerate(axes):
        if c >= len(centers):
            ax.axis("off")
            continue
        mine = assign == c
        ax.scatter(points[~mine, 0], points[~mine, 1], s=size, c=other,
                   linewidths=0, alpha=alpha, zorder=1)
        ax.scatter(points[mine, 0], points[mine, 1], s=size, c=blue,
                   linewidths=0, alpha=alpha, zorder=2)
        ax.scatter(np.delete(centers, c, 0)[:, 0], np.delete(centers, c, 0)[:, 1],
                   s=60, marker="X", c=axis_c, edgecolors="white", linewidths=1.5, zorder=3)
        ax.scatter(centers[c, 0], centers[c, 1], s=140, marker="X", c=ink,
                   edgecolors="white", linewidths=2, zorder=4)
        ax.set_title(f"Cluster {c}: {mine.sum()} points", color=ink, fontsize=12, loc="left")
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

    sub = f"Total distance {total:.3f}"
    if optimum is not None:
        sub += f"  (exact optimum {optimum:.3f})"
    fig.suptitle(f"Balanced k-means, {n_pts} points, {len(centers)} clusters\n{sub}",
                 color=ink, fontsize=13, x=0.06, ha="left")
    fig.text(0.06, 0.005, "Blue: points in this cluster   Gray: other points   "
             "Black X: this centroid   Gray X: other centroids", color=ink2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"\nSaved plot to {path}")
    plt.show()


if PLOT:
    try:
        plot_clusters(data_points, best_assign, centroids,
                      Dis[np.arange(N), best_assign].sum(), optimum)
    except ImportError:
        print("\nTo see the plot, install matplotlib:  .\\.venv\\Scripts\\python.exe -m pip install matplotlib")
