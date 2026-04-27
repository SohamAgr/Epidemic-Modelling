import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ----------------------------
# 1. Parameters
# ----------------------------
N = 200           # reduced for visualization clarity
p = 0.05
beta = 0.005
gamma = 0.01
T = 100
initial_infected_count = 5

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
# 4. Run SIR simulation
# ----------------------------
for t in range(T):
    new_state = state.copy()

    for node in G.nodes():
        if state[node] == 1:
            # Infect neighbors
            for neighbor in G.neighbors(node):
                if state[neighbor] == 0 and np.random.rand() < beta:
                    new_state[neighbor] = 1

            # Recover
            if np.random.rand() < gamma:
                new_state[node] = 2

    state = new_state

    if all(s != 1 for s in state.values()):
        break

# ----------------------------
# 5. Network visualization
# ----------------------------
color_map = []
for node in G.nodes():
    if state[node] == 0:
        color_map.append("blue")     # Susceptible
    elif state[node] == 1:
        color_map.append("red")      # Infected
    else:
        color_map.append("green")    # Recovered

plt.figure(figsize=(9, 9))
pos = nx.spring_layout(G, seed=42)
nx.draw_networkx(
    G,
    pos,
    node_color=color_map,
    node_size=80,
    edge_color="lightgray"
)

plt.title("SIR Model on Random Network\nBlue = S, Red = I, Green = R")
plt.show()
