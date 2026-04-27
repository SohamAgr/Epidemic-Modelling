import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ----------------------------
# Parameters
# ----------------------------
N = 200
p = 0.05

beta = 0.03     # infection probability
gamma = 0.02    # recovery probability
delta = 0.01   # loss of immunity (R -> S)

T = 400
initial_infected_count = 10

# ----------------------------
# Create random network
# ----------------------------
G = nx.erdos_renyi_graph(N, p)

# ----------------------------
# States: 0=S, 1=I, 2=R
# ----------------------------
state = {node: 0 for node in G.nodes()}

initial_infected = random.sample(list(G.nodes()), initial_infected_count)
for node in initial_infected:
    state[node] = 1

# ----------------------------
# Track counts
# ----------------------------
S_count = []
I_count = []
R_count = []

# ----------------------------
# Simulation loop
# ----------------------------
for t in range(T):
    new_state = state.copy()

    for node in G.nodes():

        # --------------------
        # Infected node
        # --------------------
        if state[node] == 1:
            # infect neighbors
            for nbr in G.neighbors(node):
                if state[nbr] == 0 and np.random.rand() < beta:
                    new_state[nbr] = 1

            # recovery
            if np.random.rand() < gamma:
                new_state[node] = 2

        # --------------------
        # Recovered node
        # --------------------
        elif state[node] == 2:
            if np.random.rand() < delta:
                new_state[node] = 0

    state = new_state

    # count S I R
    S = sum(1 for s in state.values() if s == 0)
    I = sum(1 for s in state.values() if s == 1)
    R = sum(1 for s in state.values() if s == 2)

    S_count.append(S)
    I_count.append(I)
    R_count.append(R)

# ----------------------------
# Plot results
# ----------------------------
plt.figure(figsize=(10,6))
plt.plot(S_count, label="Susceptible")
plt.plot(I_count, label="Infected")
plt.plot(R_count, label="Recovered")

plt.xlabel("Time")
plt.ylabel("Number of nodes")
plt.title("SIRS Model on Random Network")
plt.legend()
plt.grid(True)
plt.show()


# probability of getting vaccinated using game theory
# parameters:  a = 0.45, b = 0.3, d = 0.002, e = 0.5, f = 0 and h = 0.2
# keep alpha = 1, check utilities based on paramters
# pseudocode in paper
# based on utilities calculate pj - prob of getting vaccinate. if it comes less than 0 keep it as 0, if more than 1, keep at 1
# currently using monte carlo. do using gilespy model - delta t, based on each function measure probability and decide after each (variable) delta t
# in my case delta t is fixed
    