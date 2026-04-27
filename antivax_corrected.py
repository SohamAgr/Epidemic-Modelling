import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ==============================
# PARAMETERS
# ==============================

N = 1024
p_edge = 10 / N

beta = 0.025
tau_I = 10
gamma = 1 / tau_I
p_rec = 1 - np.exp(-gamma)

# Payoff parameters (paper-consistent)
a, b = 0.45, 0.3
c, d = 0.45, 0.002
e, f_par = 0.5, 0
g, h = 0.5, 0.2

# Anti-vax fraction
anti_vax_frac = .50

# Initial infection (0.5%)
I0_count = max(1, int(0.005 * N))

Tmax = 140


# ==============================
# FUNCTIONS
# ==============================

def compute_fp_fi(node, G, state, alpha, global_I):

    neigh = list(G.neighbors(node))
    k = len(neigh)

    if k == 0:
        return 0.0, 0.0

    infected_neighbors = sum(1 for n in neigh if state[n] == "I")
    protected_neighbors = sum(1 for n in neigh if state[n] in ["R", "V"])

    f_p = protected_neighbors / k
    local_i = infected_neighbors / k
    global_i = global_I / N

    # paper equation
    f_i = alpha * global_i + (1 - alpha) * local_i

    return f_p, f_i


def vaccination_probability(node, G, state, alpha, global_I, is_antivax):

    # 🔴 HARD CONSTRAINT (correct modeling)
    if is_antivax[node]:
        return 0.0

    f_p, f_i = compute_fp_fi(node, G, state, alpha, global_I)

    U_nv = a*f_p + b
    U_nn = c*f_p + d
    U_vn = e*f_i + f_par
    U_vv = g*f_i + h

    denom = (U_vv + U_nn - U_nv - U_vn)

    if abs(denom) < 1e-12:
        pj = 0.0
    else:
        pj = (U_nn - U_vn) / denom

    return max(0.0, min(1.0, pj))


# ==============================
# GILLESPIE SIMULATION
# ==============================

def run_gillespie(alpha_val):

    G = nx.erdos_renyi_graph(N, p_edge)

    state = {n: "S" for n in G.nodes()}
    infection_time = {}

    # ==========================
    # ANTI-VAX ASSIGNMENT
    # ==========================

    num_antivax = int(anti_vax_frac * N)
    antivax_nodes = set(random.sample(list(G.nodes()), num_antivax))
    is_antivax = {n: (n in antivax_nodes) for n in G.nodes()}

    # ==========================
    # INITIAL INFECTION
    # ==========================

    global_I = 0
    for n in random.sample(list(G.nodes()), I0_count):
        state[n] = "I"
        infection_time[n] = 0
        global_I += 1

    global_R = 0
    global_V = 0

    # history
    time_hist = [0.0]
    S_hist = [1.0 - I0_count/N]
    I_hist = [global_I/N]
    R_hist = [0.0]
    V_hist = [0.0]

    t = 0

    while t < Tmax:

        infection_list = []
        vaccination_rates = {}
        recovery_candidates = []

        # ==========================
        # BUILD EVENTS (recomputed each step)
        # ==========================

        for node in G.nodes():

            if state[node] == "S":

                infected_neighbors = sum(
                    1 for nbr in G.neighbors(node) if state[nbr] == "I"
                )

                if infected_neighbors > 0:
                    infection_list.append((node, infected_neighbors))

                pj = vaccination_probability(node, G, state, alpha_val, global_I, is_antivax)

                if pj > 0:
                    vaccination_rates[node] = pj

            elif state[node] == "I":

                if t - infection_time[node] >= tau_I:
                    recovery_candidates.append(node)

        # ==========================
        # RATES (Gillespie)
        # ==========================

        rate_inf = sum(beta * k for (_, k) in infection_list)
        rate_vac = sum(vaccination_rates.values())

        rate_total = rate_inf + rate_vac

        if rate_total == 0:
            break

        dt = -np.log(np.random.rand()) / rate_total
        t += dt

        r = np.random.rand() * rate_total

        # ==========================
        # INFECTION EVENT
        # ==========================

        if r < rate_inf:

            acc = 0
            for node, k in infection_list:
                acc += beta * k
                if acc >= r:
                    state[node] = "I"
                    infection_time[node] = t
                    global_I += 1
                    break

        # ==========================
        # VACCINATION EVENT
        # ==========================

        else:

            r2 = r - rate_inf
            acc = 0

            for node, rate in vaccination_rates.items():
                acc += rate
                if acc >= r2:
                    state[node] = "V"
                    global_V += 1
                    break

        # ==========================
        # RECOVERY (probabilistic + delay)
        # ==========================

        for node in recovery_candidates:

            if random.random() < p_rec:
                state[node] = "R"
                global_I -= 1
                global_R += 1

        # ==========================
        # RECORD
        # ==========================

        time_hist.append(t)
        S_hist.append(1.0 - (global_I + global_R + global_V) / N)
        I_hist.append(global_I / N)
        R_hist.append(global_R / N)
        V_hist.append(global_V / N)

    return time_hist, S_hist, I_hist, R_hist, V_hist


# ==============================
# OPTIONAL FILTER (avoid die-out)
# ==============================

def get_valid_simulation(alpha_val):

    for _ in range(20):
        t, S, I, R, V = run_gillespie(alpha_val)

        if (R[-1] + V[-1]) > 0.10:
            return t, S, I, R, V

    return t, S, I, R, V


# ==============================
# RUN + PLOT
# ==============================

print("Simulating with", int(anti_vax_frac*100),"% anti-vax population...")

results = {}

for alpha in [0, 1]:
    results[alpha] = get_valid_simulation(alpha)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for i, alpha_val in enumerate([0, 1]):

    t_hist, S, I, R, V = results[alpha_val]
    ax = axes[i]

    ax.plot(t_hist, S, label="Susceptible", linewidth=2.5)
    ax.plot(t_hist, I, label="Infected", linewidth=2.5)
    ax.plot(t_hist, R, label="Recovered", linewidth=2.5)
    ax.plot(t_hist, V, label="Vaccinated", linewidth=2.5)

    ax.set_xlabel("time")
    ax.set_xlim(0, Tmax)
    ax.set_ylim(-0.05, 1.05)

    if i == 0:
        ax.set_ylabel("fraction of population")
        ax.legend()

    ax.text(0.8, 0.15, f"$\\alpha={alpha_val}$", transform=ax.transAxes)

    ax.grid(True)

plt.tight_layout()
plt.show()