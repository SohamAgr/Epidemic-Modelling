import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ==============================
# PARAMETERS (UNCHANGED)
# ==============================

N = 1000
p_edge = 0.02

beta = 0.4
tau_I = 5
gamma = 1 / tau_I

alpha = 1

a = 0.45
b = 0.3
c = a
d = 0.002
e = 0.5
f_par = 0
g = e
h = 0.2

I0 = 10
Tmax = 200

# ==============================
# NETWORK
# ==============================

G = nx.erdos_renyi_graph(N, p_edge)
state = {n: "S" for n in G.nodes()}

for n in random.sample(list(G.nodes()), I0):
    state[n] = "I"

# ==============================
# STORAGE
# ==============================

S_hist, I_hist, R_hist, V_hist = [], [], [], []

# ==============================
# FUNCTIONS
# ==============================

def compute_fp_fi(node):
    neigh = list(G.neighbors(node))
    if len(neigh) == 0:
        return 0.0, 0.0

    protected = sum(1 for n in neigh if state[n] in ["R","V"])
    infected  = sum(1 for n in neigh if state[n] == "I")

    return protected/len(neigh), infected/len(neigh)


def vaccination_probability(node):
    f_p, f_i = compute_fp_fi(node)

    U_nv = a*f_p + b
    U_nn = c*f_p + d
    U_vn = e*f_i + f_par
    U_vv = g*f_i + h

    denom = (U_vv + U_nn - U_nv - U_vn)

    if abs(denom) < 1e-12:
        pj = 0.0
    else:
        pj = (U_nn - U_vn)/denom

    # clamp
    if pj < 0: pj = 0.0
    if pj > 1: pj = 1.0

    return pj

# ==============================
# GILLESPIE SIMULATION
# ==============================

t = 0

while t < Tmax:

    infection_list = []
    recovery_list  = []
    vaccination_rates = {}

    # ----- build event lists -----
    for node in G.nodes():

        if state[node] == "S":

            infected_neighbors = sum(
                1 for nbr in G.neighbors(node) if state[nbr]=="I"
            )

            if infected_neighbors > 0:
                # one infection event with rate beta * infected_neighbors
                infection_list.append((node, infected_neighbors))

            pj = vaccination_probability(node)
            if pj > 0:
                vaccination_rates[node] = alpha * pj

        elif state[node] == "I":
            recovery_list.append(node)

    # ----- compute total rates -----
    rate_inf = sum(beta*k for (_,k) in infection_list)
    rate_rec = gamma * len(recovery_list)
    rate_vac = sum(vaccination_rates.values())

    rate_total = rate_inf + rate_rec + rate_vac

    if rate_total == 0:
        break

    # ----- time step -----
    dt = -np.log(np.random.rand())/rate_total
    t += dt

    r = np.random.rand()*rate_total

    # ======================
    # choose event
    # ======================

    # infection
    if r < rate_inf:
        acc = 0
        for node,k in infection_list:
            acc += beta*k
            if acc >= r:
                state[node] = "I"
                break

    # recovery
    elif r < rate_inf + rate_rec:
        node = random.choice(recovery_list)
        state[node] = "R"

    # vaccination
    else:
        r2 = r - (rate_inf + rate_rec)
        acc = 0
        for node,rate in vaccination_rates.items():
            acc += rate
            if acc >= r2:
                state[node] = "V"
                break

    # ----- record -----
    S_hist.append(sum(1 for s in state.values() if s=="S"))
    I_hist.append(sum(1 for s in state.values() if s=="I"))
    R_hist.append(sum(1 for s in state.values() if s=="R"))
    V_hist.append(sum(1 for s in state.values() if s=="V"))

# ==============================
# PLOT
# ==============================

plt.figure(figsize=(10,6))
plt.plot(S_hist, label="S")
plt.plot(I_hist, label="I")
plt.plot(R_hist, label="R")
plt.plot(V_hist, label="V")

plt.xlabel("Events")
plt.ylabel("Nodes")
plt.title("SIRV + Game Theory Model")
plt.legend()
plt.grid(True)
plt.show()




# 1) alpha = 1 there should be a jump check graph, alpha =0, should be smooth
#so basically add paramter alpha that can be changed
# 2) time clock - acc to current model, people can recover right after getting infected, so keep a min time period before which they can recover
# 3) p = 1- e^gamma t (ignore t, keep as t=1), we can't use gamma as 1/tau directly as that is rate not probability
