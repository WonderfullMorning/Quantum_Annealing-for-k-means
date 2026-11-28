import numpy as np
import dimod
import openjij as oj # This library is for Quantum annealing simulation

# Random Generated data points (2 dimensional)
rng = np.random.default_rng()
data_points = rng.random((280, 2))  # 28 points, each (x, y)

# For simplicity
centroids = np.array([
 [0.8, 0.2],
 [0.2, 0.2],
 [0.2, 0.8],
 [0.8, 0.8]])

p_per_c = len(data_points) // len(centroids) # M = N/K

# Distance matrix is constructed
Dis = np.zeros((len(data_points), len(centroids)))
# Distance matrix is filled in this loop
for i in range(len(data_points)):
    for j in range(len(centroids)):
        difference  = data_points[i] - centroids[j]

        Dis[i][j] =  np.sum(difference**2)


# Setting penalty for balanced clusters are 1 cluster assigned per data point
P1 = 1.2 * np.max(Dis)
P2 = 1.2 * np.max(Dis)

# Qubo Dictionary
Q = {}

# Distance energy cost penalty, direct QUBO formulation for linear parts
for i in range(len(data_points)):
    for c in range(len(centroids)):
        # Q_(i,c), (i,c) = D_{i,c} - P1 + P2(1 - 2(N))
        bias = Dis[i, c] - P1 + P2 * (1 - 2 * p_per_c) # For normal annealer insert 10 * before distance matrix
        Q[((i, c), (i, c))] = bias

# Quadratic part of the Qubo formulation
for i in range(len(data_points)):
    for j in range(len(data_points)):
        for c in range(len(centroids)):
            for d in range(len(centroids)):
                # Ensure we only process unique pairs to build an upper-triangular QUBO
                if (i, c) >= (j, d):
                    continue

                # Penalising one hot encoding (every point to only 1 cluster belonging)
                if i == j and c != d:
                    Q[((i, c), (j, d))] = 2 * P1

                # Balanced K-means condition (every cluster has M/K (p_per_c) points)
                elif i != j and c == d:
                    Q[((i, c), (j, d))] = 2 * P2

# It was using normal annealer simulation before. That was the reason for the need of 10 * multiplier (weight) before the distance metric

# sampler = dimod.SimulatedAnnealingSampler()
# bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
# sampleset = sampler.sample(bqm, num_reads=100)
# This was the old normal annealer simulation

sampler = oj.SQASampler() # Quantum annealing
bqm = dimod.BinaryQuadraticModel.from_qubo(Q)
sampleset = sampler.sample(bqm, num_reads=100, num_sweeps=500) # Raise these if clusters come out unbalanced
# This is so much faster than the previous one so num_reads = 1000 can also be used

best_sample = sampleset.first.sample
assignments = {i: [] for i in range(len(data_points))}  # point -> clusters
clusters = {c: [] for c in range(len(centroids))}      # cluster -> points

for (i, c), bit_value in best_sample.items():
    if bit_value == 1:
        assignments[i].append(c)
        clusters[c].append(f"P{i}")

for c, point_list in clusters.items():
    print(f"Cluster {c}: {', '.join(point_list)}")

# Points that broke the one-hot constraint (0 or 2+ clusters)
bad = {i: v for i, v in assignments.items() if len(v) != 1}
if bad:
    print(f"\nWarning: points not assigned to exactly one cluster: {bad}")

cluster_counts = {c: sum(1 for v in assignments.values() if c in v) for c in range(len(centroids))}
print(f"\nPoints per cluster: {cluster_counts}")