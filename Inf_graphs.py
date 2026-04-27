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

# Payoff parameters
a, b = 0.45, 0.3
c, d = 0.45, 0.002
e, f_par = 0.5, 0
g, h = 0.5, 0.2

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

    f_i = alpha * global_i + (1 - alpha) * local_i

    return f_p, f_i


def vaccination_probability(node, G, state, alpha, global_I, is_antivax):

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
# INTEGRATION FUNCTION
# ==============================

def compute_I_inf(time_hist, I_hist):
    """Area under I(t) curve using trapezoidal rule"""
    area = 0
    for i in range(len(time_hist) - 1):
        dt = time_hist[i+1] - time_hist[i]
        area += 0.5 * (I_hist[i] + I_hist[i+1]) * dt
    return area


# ==============================
# GILLESPIE SIMULATION
# ==============================

def run_gillespie(alpha_val, anti_vax_frac):

    G = nx.erdos_renyi_graph(N, p_edge)

    state = {n: "S" for n in G.nodes()}
    infection_time = {}

    # anti-vax assignment
    num_antivax = int(anti_vax_frac * N)
    antivax_nodes = set(random.sample(list(G.nodes()), num_antivax))
    is_antivax = {n: (n in antivax_nodes) for n in G.nodes()}

    # initial infection
    global_I = 0
    for n in random.sample(list(G.nodes()), I0_count):
        state[n] = "I"
        infection_time[n] = 0
        global_I += 1

    global_R = 0
    global_V = 0

    time_hist = [0.0]
    I_hist = [global_I/N]
    V_hist = [0.0]

    t = 0

    while t < Tmax:

        infection_list = []
        vaccination_rates = {}
        recovery_candidates = []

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

        rate_inf = sum(beta * k for (_, k) in infection_list)
        rate_vac = sum(vaccination_rates.values())
        rate_total = rate_inf + rate_vac

        if rate_total == 0:
            break

        dt = -np.log(np.random.rand()) / rate_total
        t += dt

        r = np.random.rand() * rate_total

        if r < rate_inf:

            acc = 0
            for node, k in infection_list:
                acc += beta * k
                if acc >= r:
                    state[node] = "I"
                    infection_time[node] = t
                    global_I += 1
                    break

        else:

            r2 = r - rate_inf
            acc = 0

            for node, rate in vaccination_rates.items():
                acc += rate
                if acc >= r2:
                    state[node] = "V"
                    global_V += 1
                    break

        # recovery
        for node in recovery_candidates:
            if random.random() < p_rec:
                state[node] = "R"
                global_I -= 1
                global_R += 1

        time_hist.append(t)
        I_hist.append(global_I / N)
        V_hist.append(global_V / N)

    return time_hist, I_hist, V_hist


# ==============================
# OLD PLOTS (COMMENTED)
# ==============================

"""
results = {}

for alpha in [0, 1]:
    results[alpha] = get_valid_simulation(alpha)

# plotting block here...
"""


# ==============================
# NEW ANALYSIS (FASTER + AVERAGED)
# ==============================

anti_vax_range = np.linspace(0, 1, 12)

runs_per_q = 5   # 🔥 averaging (tune this)

V_inf_alpha0 = []
V_inf_alpha1 = []

I_inf_alpha0 = []
I_inf_alpha1 = []

print("Running anti-vax sweep with averaging...")

for q in anti_vax_range:

    print(f"q = {round(q,2)}")

    V0_runs, I0_runs = [], []
    V1_runs, I1_runs = [], []

    for _ in range(runs_per_q):

        # alpha = 0
        t, I, V = run_gillespie(0, q)
        V0_runs.append(V[-1])
        I0_runs.append(compute_I_inf(t, I))

        # alpha = 1
        t, I, V = run_gillespie(1, q)
        V1_runs.append(V[-1])
        I1_runs.append(compute_I_inf(t, I))

    # average over runs
    V_inf_alpha0.append(np.mean(V0_runs))
    I_inf_alpha0.append(np.mean(I0_runs))

    V_inf_alpha1.append(np.mean(V1_runs))
    I_inf_alpha1.append(np.mean(I1_runs))


# ==============================
# PLOTS
# ==============================

fig, axs = plt.subplots(1, 2, figsize=(14,5))

# V_inf
axs[0].plot(anti_vax_range, V_inf_alpha0, label="alpha=0")
axs[0].plot(anti_vax_range, V_inf_alpha1, label="alpha=1")
axs[0].set_title("V_inf vs Anti-vax fraction")
axs[0].set_xlabel("Anti-vax fraction")
axs[0].set_ylabel("Final vaccinated fraction")
axs[0].legend()
axs[0].grid(True)

# I_inf
axs[1].plot(anti_vax_range, I_inf_alpha0, label="alpha=0")
axs[1].plot(anti_vax_range, I_inf_alpha1, label="alpha=1")
axs[1].set_title("I_inf vs Anti-vax fraction")
axs[1].set_xlabel("Anti-vax fraction")
axs[1].set_ylabel("Infection burden (area under I)")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()