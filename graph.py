# SIR model on a random network (Erdos-Renyi graph)

import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ----------------------------
# 1. Parameters
# ----------------------------
N = 1000          # number of nodes
p = 0.1           # probability of edge creation
beta = 0.03       # infection probability per contact per time step
gamma = 0.01      # recovery probability per time step
T = 200           # number of time steps
initial_infected_count = 10

# ----------------------------
# 2. Create random network
# ----------------------------
G = nx.erdos_renyi_graph(N, p)

# ----------------------------
# 3. Initialize states
# 0 = Susceptible, 1 = Infected, 2 = Recovered
# ----------------------------
state = {node: 0 for node in G.nodes()}

initial_infected = random.sample(list(G.nodes()), initial_infected_count)
for node in initial_infected:
    state[node] = 1

# ----------------------------
# 4. Lists to store S, I, R counts
# ----------------------------
S_count = []
I_count = []
R_count = []

# ----------------------------
# 5. Simulation loop
# ----------------------------
for t in range(T):
    new_state = state.copy()

    for node in G.nodes():
        if state[node] == 1:  # infected node
            # Try to infect neighbors
            for neighbor in G.neighbors(node):
                if state[neighbor] == 0:
                    if np.random.rand() < beta:
                        new_state[neighbor] = 1

            # Try to recover
            if np.random.rand() < gamma:
                new_state[node] = 2

    state = new_state

    # Count states
    S_count.append(sum(1 for s in state.values() if s == 0))
    I_count.append(sum(1 for s in state.values() if s == 1))
    R_count.append(sum(1 for s in state.values() if s == 2))

    # Stop early if epidemic is over
    if I_count[-1] == 0:
        break

# ----------------------------
# 6. Plot results
# ----------------------------
plt.figure(figsize=(10, 6))
plt.plot(S_count, label="Susceptible")
plt.plot(I_count, label="Infected")
plt.plot(R_count, label="Recovered")

plt.xlabel("Time steps")
plt.ylabel("Number of nodes")
plt.title("SIR Model on Random Network (N=1000, p=0.1)")
plt.legend()
plt.grid(True)
plt.show()
