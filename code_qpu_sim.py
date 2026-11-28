"""
GPU simulator that mimics a D-Wave QPU run, for the same balanced k-means QUBO
as code.py / code_dwave.py.

What it imitates (the parts that change your results on real hardware):
  1. QUBO -> Ising conversion            (the QPU works with spins h, J)
  2. Minor embedding into the qubit graph (chains of physical qubits,
     chain strength = Ocean's default "uniform torque compensation")
  3. Auto-scaling into the QPU's h/J range (everything is squeezed so the
     largest value fits, which shrinks the distance information)
  4. Integrated control errors (ICE)     (Gaussian noise on h and J)
  5. The annealing itself                 (simulated quantum annealing with the
     transverse-field schedule A(s), B(s) at the QPU's temperature)
  6. Read-out and unembedding             (majority vote per chain, chain breaks)

What it does NOT imitate: real coherent quantum dynamics, freeze-out details,
flux noise, readout errors and qubit-to-qubit calibration differences. Monte
Carlo sweeps are not microseconds, so there is no annealing_time setting.

Requirements: numpy, torch (CUDA build). For embedding (TOPOLOGY != None)
also minorminer + dwave_networkx, which come with:  pip install dwave-ocean-sdk
"""
import json
import math
import os
import time

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_POINTS = 100           # use the same value and SEED in code_dwave.py to compare
SEED = 42

NUM_READS = 1000
NUM_SWEEPS = 1000       # Monte Carlo sweeps per anneal (more = slower, gentler anneal)
TROTTER = 16            # Trotter slices (copies) for the quantum part; must be even

TOPOLOGY = "zephyr"     # "zephyr"  = ideal Advantage2 graph (Zephyr Z12)
                        # "pegasus" = ideal Advantage graph (Pegasus P16)
                        # "leap"    = your real QPU's working graph and h/J ranges,
                        #             downloaded from Leap (no QPU time used)
                        # None      = no embedding, run the logical problem directly
CHAIN_STRENGTH = None   # None = Ocean's default rule

TEMPERATURE_MK = 15.8   # QPU temperature in millikelvin
H_RANGE = 4.0           # |h| limit after auto-scaling (check solver.properties['h_range'])
J_RANGE = 1.0           # |J| limit after auto-scaling (check solver.properties['j_range'])
ICE_SIGMA_H = 0.03      # control-error noise, in the scaled units (illustrative values)
ICE_SIGMA_J = 0.015
NOISE_GROUPS = 8        # reads are split into groups; each group gets its own J noise

SCHEDULE_CSV = None     # optional: CSV with columns s, A, B in GHz exported from
                        # your QPU's published anneal-schedule spreadsheet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Annealing schedule
# ---------------------------------------------------------------------------
def default_schedule(s):
    """Illustrative A(s), B(s) in GHz with the usual shape: A falls from ~6 GHz
    to 0, B rises to ~5 GHz, crossing near s = 0.3. Not a calibrated schedule."""
    A = 6.0 * (1.0 - s) * math.exp(-6.0 * s)
    B = 0.2 + 5.0 * s ** 1.5
    return A, B


def load_schedule_csv(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    cols = data.dtype.names
    s_col, a_col, b_col = cols[0], cols[1], cols[2]
    s_arr, a_arr, b_arr = data[s_col], data[a_col], data[b_col]
    return lambda s: (float(np.interp(s, s_arr, a_arr)), float(np.interp(s, s_arr, b_arr)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def qubo_to_arrays(Q):
    """dict QUBO {(u, v): coeff} -> labels, linear vector, symmetric coupling matrix.
    Energy: E(x) = lin @ x + 0.5 * x @ quad @ x."""
    labels = sorted({u for key in Q for u in key}, key=repr)
    idx = {u: k for k, u in enumerate(labels)}
    n = len(labels)
    lin = np.zeros(n)
    quad = np.zeros((n, n))
    for (u, v), c in Q.items():
        if u == v:
            lin[idx[u]] += c
        else:
            quad[idx[u], idx[v]] += c
            quad[idx[v], idx[u]] += c
    return labels, lin, quad


def greedy_coloring(J):
    """Colour the coupling graph so no two coupled spins share a colour.
    Spins of one colour can then be updated at the same time on the GPU."""
    n = J.shape[0]
    adj = [np.flatnonzero(J[i]) for i in range(n)]
    order = sorted(range(n), key=lambda i: -len(adj[i]))
    color = -np.ones(n, dtype=int)
    for i in order:
        used = set(color[adj[i]].tolist())
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return [np.flatnonzero(color == c) for c in range(color.max() + 1)]


def uniform_torque_compensation(J, prefactor=1.414):
    """Ocean's default chain-strength rule, applied to the logical Ising couplings."""
    vals = J[np.triu_indices_from(J, 1)]
    vals = vals[vals != 0]
    if len(vals) == 0:
        return 1.0
    avg_degree = (J != 0).sum(1).mean()
    return prefactor * math.sqrt((vals ** 2).mean()) * math.sqrt(avg_degree)


def get_target_graph(topology):
    """Return (adjacency dict, h_range, j_range) for the chosen QPU graph."""
    h_range, j_range = H_RANGE, J_RANGE
    if topology == "zephyr":
        import dwave_networkx as dnx
        T = dnx.zephyr_graph(12, 4)
    elif topology == "pegasus":
        import dwave_networkx as dnx
        T = dnx.pegasus_graph(16)
    elif topology == "leap":
        from dwave.system import DWaveSampler
        qpu = DWaveSampler()
        T = qpu.to_networkx_graph()
        h_range = max(abs(x) for x in qpu.properties["h_range"])
        j_range = max(abs(x) for x in qpu.properties["j_range"])
        print(f"Using real graph of {qpu.solver.name}: {T.number_of_nodes()} qubits")
    else:
        raise ValueError(topology)
    return {u: set(T[u]) for u in T.nodes}, h_range, j_range


def find_embedding(J_logical, target_adj, cache_file=None, seed=None):
    """Minor-embed the logical coupling graph (indices 0..n-1); cached on disk."""
    n = J_logical.shape[0]
    if cache_file and os.path.exists(cache_file):
        with open(cache_file) as f:
            emb = {int(k): v for k, v in json.load(f).items()}
        if len(emb) == n and all(q in target_adj for ch in emb.values() for q in ch):
            print(f"Loaded embedding from {cache_file}")
            return emb
    import minorminer
    edges = [(int(i), int(j)) for i, j in zip(*np.nonzero(np.triu(J_logical, 1)))]
    target_edges = [(u, v) for u in target_adj for v in target_adj[u] if u < v]
    print(f"Finding embedding for {n} variables / {len(edges)} couplings (can take a minute)...")
    t0 = time.perf_counter()
    kw = {"random_seed": int(seed)} if seed is not None else {}
    emb = minorminer.find_embedding(edges, target_edges, timeout=300, **kw)
    if not emb or len(emb) < n:
        raise RuntimeError("No embedding found - the problem is too large or too dense for this graph.")
    emb = {int(k): [int(q) for q in v] for k, v in emb.items()}
    print(f"Embedding found in {time.perf_counter() - t0:.1f} s")
    if cache_file:
        with open(cache_file, "w") as f:
            json.dump(emb, f)
    return emb


def embed_ising(h, J, embedding, target_adj, chain_strength):
    """Logical (h, J) -> physical (h, J) on the qubits used by the chains."""
    qubits = sorted({q for ch in embedding.values() for q in ch})
    pidx = {q: k for k, q in enumerate(qubits)}
    m = len(qubits)
    hp = np.zeros(m)
    Jp = np.zeros((m, m))
    for v, chain in embedding.items():
        for q in chain:
            hp[pidx[q]] += h[v] / len(chain)
        for a in range(len(chain)):                 # chain couplers: ferromagnetic
            for b in range(a + 1, len(chain)):
                qa, qb = chain[a], chain[b]
                if qb in target_adj[qa]:
                    Jp[pidx[qa], pidx[qb]] = Jp[pidx[qb], pidx[qa]] = -chain_strength
    for u, v in zip(*np.nonzero(np.triu(J, 1))):     # logical couplers: spread over links
        links = [(a, b) for a in embedding[u] for b in embedding[v] if b in target_adj[a]]
        if not links:
            raise RuntimeError(f"Embedding has no coupler between chains {u} and {v}")
        for a, b in links:
            Jp[pidx[a], pidx[b]] += J[u, v] / len(links)
            Jp[pidx[b], pidx[a]] += J[u, v] / len(links)
    chain_matrix = np.zeros((len(embedding), m))
    for v, chain in embedding.items():
        chain_matrix[v, [pidx[q] for q in chain]] = 1
    return hp, Jp, chain_matrix


# ---------------------------------------------------------------------------
# Simulated quantum annealing on the GPU (path-integral Monte Carlo)
#   H(s) = -A(s)/2 * sum_i X_i  +  B(s)/2 * (sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j)
# Each read is TROTTER coupled classical copies of the spins. Updates run in
# parallel over reads, over every other Trotter slice, and over one colour
# class of spins at a time.
# ---------------------------------------------------------------------------
def sqa_gpu(h, J, colors, num_reads, num_sweeps, trotter, temperature_mk,
            schedule, sigma_h, sigma_J, noise_groups):
    assert trotter % 2 == 0, "TROTTER must be even"
    dt = torch.float32
    n = len(h)
    G = max(1, min(noise_groups, num_reads))
    Rb = math.ceil(num_reads / G)
    Hh = trotter // 2
    beta = 1.0 / (temperature_mk * 1e-3 * 20.8366)    # 1 / (k_B T) in 1/GHz

    h_t = torch.as_tensor(h, dtype=dt, device=device)
    J_t = torch.as_tensor(J, dtype=dt, device=device)
    mask = (J_t != 0).to(dt)

    # Integrated control errors: one J realisation per group, h noise per read
    noise = torch.triu(torch.randn(G, n, n, device=device), 1) * sigma_J
    noise = noise + torch.transpose(noise, 1, 2)
    Jg = J_t + noise * mask
    hr = h_t + sigma_h * torch.randn(G, Rb, n, device=device)

    # Spins: even and odd Trotter slices stored separately, values +1 / -1
    s_even = (torch.rand(G, Rb, Hh, n, device=device) < 0.5).to(dt) * 2 - 1
    s_odd = (torch.rand(G, Rb, Hh, n, device=device) < 0.5).to(dt) * 2 - 1
    color_idx = [torch.as_tensor(c, dtype=torch.long, device=device) for c in colors]

    for k in range(num_sweeps):
        sk = (k + 0.5) / num_sweeps
        A, B = schedule(sk)
        x = max(beta * (A / 2) / trotter, 1e-30)
        j_perp = -0.5 * math.log(math.tanh(x))         # coupling between Trotter slices
        c_prob = beta / trotter

        for parity in (0, 1):
            if parity == 0:
                cur_s, nb = s_even, s_odd + torch.roll(s_odd, 1, 2)
            else:
                cur_s, nb = s_odd, s_even + torch.roll(s_even, -1, 2)
            for C in color_idx:
                spin = cur_s[..., C]
                field = torch.matmul(cur_s.reshape(G, Rb * Hh, n), Jg[:, :, C])
                field = field.reshape(G, Rb, Hh, -1) + hr[..., C][:, :, None, :]
                # change of the classical action if these spins flip
                dS = -c_prob * B * spin * field + 2 * j_perp * spin * nb[..., C]
                flip = torch.rand_like(spin) < torch.exp(-torch.clamp(dS, min=0))
                cur_s[..., C] = torch.where(flip, -spin, spin)

    return s_even[:, :, 0, :].reshape(G * Rb, n)[:num_reads]   # read out one slice


# ---------------------------------------------------------------------------
# Main entry point: use it like a sampler
# ---------------------------------------------------------------------------
def simulate_qpu(Q, num_reads=NUM_READS, num_sweeps=NUM_SWEEPS, trotter=TROTTER,
                 topology=TOPOLOGY, chain_strength=CHAIN_STRENGTH,
                 temperature_mk=TEMPERATURE_MK, sigma_h=ICE_SIGMA_H, sigma_J=ICE_SIGMA_J,
                 noise_groups=NOISE_GROUPS, schedule=None, embedding_cache=None, seed=None):
    """Mimic a D-Wave QPU call on a QUBO dict. Returns a dict with:
    samples (reads x vars, 0/1, best first), labels, energies (QUBO),
    chain_break_fraction (per read), and info."""
    if seed is not None:
        torch.manual_seed(seed)
    schedule = schedule or default_schedule
    labels, lin, quad = qubo_to_arrays(Q)
    n = len(labels)

    # 1) QUBO -> Ising, x = (1 + s) / 2
    h = lin / 2 + quad.sum(1) / 4
    J = quad / 4

    # 2) embedding
    info = {"logical_variables": n}
    if topology:
        target_adj, h_range, j_range = get_target_graph(topology)
        emb = find_embedding(J, target_adj, embedding_cache, seed)
        cs = chain_strength or uniform_torque_compensation(J)
        hp, Jp, chain_matrix = embed_ising(h, J, emb, target_adj, cs)
        lengths = chain_matrix.sum(1)
        info.update(physical_qubits=int(chain_matrix.shape[1]), longest_chain=int(lengths.max()),
                    chain_strength=cs)
    else:
        h_range, j_range = H_RANGE, J_RANGE
        hp, Jp, chain_matrix = h, J, np.eye(n)

    # 3) auto-scale into the hardware range
    scale = max(np.abs(hp).max() / h_range, np.abs(Jp).max() / j_range)
    if scale > 0:
        hp, Jp = hp / scale, Jp / scale
    info["autoscale_factor"] = float(scale)

    # 4 + 5) anneal with control errors
    colors = greedy_coloring(Jp)
    info["colors"] = len(colors)
    t0 = time.perf_counter()
    spins = sqa_gpu(hp, Jp, colors, num_reads, num_sweeps, trotter, temperature_mk,
                    schedule, sigma_h, sigma_J, noise_groups)
    if device.type == "cuda":
        torch.cuda.synchronize()
    info["anneal_seconds"] = time.perf_counter() - t0
    spins = spins.detach().cpu().numpy()

    # 6) unembed: majority vote per chain, random tie-break
    sums = spins @ chain_matrix.T
    lengths = chain_matrix.sum(1)
    broken = np.abs(sums) != lengths[None, :]
    rng = np.random.default_rng(seed)
    ties = rng.choice([-1.0, 1.0], size=sums.shape)
    logical = np.where(sums > 0, 1.0, np.where(sums < 0, -1.0, ties))
    x = ((logical + 1) / 2).astype(int)

    energies = x @ lin + 0.5 * np.einsum("ri,ij,rj->r", x, quad, x)
    order = np.argsort(energies)
    return {"samples": x[order], "labels": labels, "energies": energies[order],
            "chain_break_fraction": broken.mean(1)[order], "info": info}


# ---------------------------------------------------------------------------
# Same balanced k-means problem as the other scripts
# ---------------------------------------------------------------------------
def build_kmeans_qubo(data_points, centroids):
    N, K = len(data_points), len(centroids)
    M = N // K
    Dis = ((data_points[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    P1 = P2 = 1.2 * Dis.max()
    Q = {}
    for i in range(N):
        for c in range(K):
            Q[((i, c), (i, c))] = Dis[i, c] - P1 + P2 * (1 - 2 * M)
    for i in range(N):
        for c in range(K):
            for d in range(c + 1, K):
                Q[((i, c), (i, d))] = 2 * P1
    for c in range(K):
        for i in range(N):
            for j in range(i + 1, N):
                Q[((i, c), (j, c))] = 2 * P2
    return Q, Dis


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    data_points = rng.random((N_POINTS, 2))
    centroids = np.array([[0.8, 0.2], [0.2, 0.2], [0.2, 0.8], [0.8, 0.8]])
    N, K = len(data_points), len(centroids)
    M = N // K

    print(f"Running on: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    Q, Dis = build_kmeans_qubo(data_points, centroids)
    schedule = load_schedule_csv(SCHEDULE_CSV) if SCHEDULE_CSV else None
    cache = f"embedding_{TOPOLOGY}_N{N}_K{K}.json" if TOPOLOGY else None
    res = simulate_qpu(Q, schedule=schedule, embedding_cache=cache, seed=SEED)

    info = res["info"]
    print(f"\n{info['logical_variables']} logical variables", end="")
    if "physical_qubits" in info:
        print(f" -> {info['physical_qubits']} qubits, longest chain {info['longest_chain']}, "
              f"chain strength {info['chain_strength']:.2f}", end="")
    print(f"\nAuto-scale factor: {info['autoscale_factor']:.2f}  |  colours: {info['colors']}  |  "
          f"anneal: {info['anneal_seconds']:.1f} s")
    print(f"Mean chain break fraction: {res['chain_break_fraction'].mean():.3f}")

    # Check every read: one cluster per point and M points per cluster
    pos = {lab: k for k, lab in enumerate(res["labels"])}
    cols = np.array([[pos[(i, c)] for c in range(K)] for i in range(N)])
    X = res["samples"][:, cols]                         # reads x N x K
    valid = (X.sum(2) == 1).all(1) & (X.sum(1) == M).all(1)
    print(f"Valid reads: {valid.sum()} / {len(valid)} ({valid.mean():.1%})")

    one_hot_ok = (X.sum(2) == 1).mean()
    print(f"Points with exactly one cluster (all reads): {one_hot_ok:.1%}")
    if valid.any():
        best = X[np.flatnonzero(valid)[0]]              # lowest-energy valid read
        print("Best valid read:")
    else:
        best = X[0]
        bad = np.flatnonzero(best.sum(1) != 1)
        print(f"No valid read. Lowest-energy read breaks one-hot for points {bad.tolist()}:")
    for c in range(K):
        print(f"Cluster {c}: {', '.join(f'P{i}' for i in np.flatnonzero(best[:, c]))}")
    print(f"\nPoints per cluster: {dict(enumerate(best.sum(0).tolist()))} (target {M} each)")
    if valid.any():
        print(f"Total distance of best valid read: {Dis[best.astype(bool)].sum():.4f}")
    try:
        from scipy.optimize import linear_sum_assignment
        cost = np.repeat(Dis, M, axis=1)               # each centroid has M slots
        r, cidx = linear_sum_assignment(cost)
        print(f"Exact optimum (for reference):  {cost[r, cidx].sum():.4f}")
    except ImportError:
        pass
