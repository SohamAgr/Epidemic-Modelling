import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ==============================
# PARAMETERS
# ==============================

N = 1024
p_edge = 10 / N

tau_I = 10
gamma = 1 / tau_I

# FIXED R0
R0_target = 5

k_mean = p_edge * (N - 1)
beta = R0_target * gamma / k_mean

print("Using fixed R0 =", R0_target)
print("Computed beta =", beta)

# Payoff parameters
a, b = 0.45, 0.3
c, d = 0.45, 0.002
e, f_par = 0.5, 0
g, h = 0.5, 0.2

I0_count = max(1, int(0.005 * N))
Tmax = 140


# ==============================
# INTEGRATION FUNCTION
# ==============================

def compute_I_inf(time_hist, I_hist):
    area = 0
    for i in range(len(time_hist) - 1):
        dt = time_hist[i+1] - time_hist[i]
        area += 0.5 * (I_hist[i] + I_hist[i+1]) * dt
    return area


# ==============================
# FAST GILLESPIE
# ==============================

def run_gillespie(alpha_val, anti_vax_frac):

    G = nx.erdos_renyi_graph(N, p_edge)

    neighbors = [list(G.neighbors(i)) for i in range(N)]
    degree = [len(neighbors[i]) for i in range(N)]

    state = ["S"] * N
    infection_time = [0.0] * N

    infected_count = [0] * N
    protected_count = [0] * N

    # anti-vax
    is_antivax = [False] * N
    antivax_nodes = random.sample(range(N), int(anti_vax_frac * N))
    for n in antivax_nodes:
        is_antivax[n] = True

    # initial infection
    global_I = 0
    for n in random.sample(range(N), I0_count):
        state[n] = "I"
        infection_time[n] = 0
        global_I += 1

    # initialize infected_count
    for node in range(N):
        if state[node] == "I":
            for nbr in neighbors[node]:
                infected_count[nbr] += 1

    global_R = 0
    global_V = 0

    time_hist = [0.0]
    I_hist = [global_I / N]
    V_hist = [0.0]

    t = 0

    while t < Tmax:

        infection_list = []
        vaccination_rates = []
        vaccination_nodes = []
        recovery_nodes = []

        global_i = global_I / N

        for node in range(N):

            if state[node] == "S":

                k = degree[node]
                if k == 0:
                    continue

                inf_nbrs = infected_count[node]

                if inf_nbrs > 0:
                    infection_list.append((node, inf_nbrs))

                if not is_antivax[node]:

                    f_p = protected_count[node] / k
                    local_i = inf_nbrs / k
                    f_i = alpha_val * global_i + (1 - alpha_val) * local_i

                    U_nv = a*f_p + b
                    U_nn = c*f_p + d
                    U_vn = e*f_i + f_par
                    U_vv = g*f_i + h

                    denom = (U_vv + U_nn - U_nv - U_vn)

                    if abs(denom) > 1e-12:
                        pj = (U_nn - U_vn) / denom
                        pj = max(0.0, min(1.0, pj))  # clamp

                        vaccination_rates.append(pj)
                        vaccination_nodes.append(node)

            elif state[node] == "I":
                recovery_nodes.append(node)

        # ======================
        # RATES
        # ======================

        if infection_list:
            inf_rates = np.array([beta * k for (_, k) in infection_list])
            rate_inf = inf_rates.sum()
        else:
            rate_inf = 0

        if vaccination_rates:
            vac_rates = np.array(vaccination_rates)
            rate_vac = vac_rates.sum()
        else:
            rate_vac = 0

        if recovery_nodes:
            rec_rates = np.full(len(recovery_nodes), gamma)
            rate_rec = rec_rates.sum()
        else:
            rate_rec = 0

        rate_total = rate_inf + rate_vac + rate_rec

        if rate_total == 0:
            break

        dt = -np.log(np.random.rand()) / rate_total
        t += dt

        r = np.random.rand() * rate_total

        # ======================
        # EVENT SELECTION
        # ======================

        if r < rate_inf:
            cum = np.cumsum(inf_rates)
            idx = np.searchsorted(cum, r)
            node = infection_list[idx][0]

            if state[node] == "S":
                state[node] = "I"
                infection_time[node] = t
                global_I += 1

                for nbr in neighbors[node]:
                    infected_count[nbr] += 1

        elif r < rate_inf + rate_vac:
            r2 = r - rate_inf
            cum = np.cumsum(vac_rates)
            idx = np.searchsorted(cum, r2)
            node = vaccination_nodes[idx]

            if state[node] == "S":
                state[node] = "V"
                global_V += 1

                for nbr in neighbors[node]:
                    protected_count[nbr] += 1

        else:
            r3 = r - rate_inf - rate_vac
            cum = np.cumsum(rec_rates)
            idx = np.searchsorted(cum, r3)
            node = recovery_nodes[idx]

            if state[node] == "I":
                state[node] = "R"
                global_I -= 1
                global_R += 1

                for nbr in neighbors[node]:
                    infected_count[nbr] -= 1

        time_hist.append(t)
        I_hist.append(global_I / N)
        V_hist.append(global_V / N)

    return time_hist, I_hist, V_hist


# ==============================
# ANALYSIS
# ==============================

anti_vax_range = np.linspace(0, 1, 12)
runs_per_q = 30

V_inf_alpha0, V_std_alpha0 = [], []
V_inf_alpha1, V_std_alpha1 = [], []
I_inf_alpha0, I_std_alpha0 = [], []
I_inf_alpha1, I_std_alpha1 = [], []

print("Running simulation with fixed R0...")

for q in anti_vax_range:

    print(f"q = {round(q,2)}")

    V0_runs, I0_runs = [], []
    V1_runs, I1_runs = [], []

    for _ in range(runs_per_q):

        t, I, V = run_gillespie(0, q)
        V0_runs.append(V[-1])
        I0_runs.append(compute_I_inf(t, I))

        t, I, V = run_gillespie(1, q)
        V1_runs.append(V[-1])
        I1_runs.append(compute_I_inf(t, I))

    V_inf_alpha0.append(np.mean(V0_runs))
    V_std_alpha0.append(np.std(V0_runs))

    I_inf_alpha0.append(np.mean(I0_runs))
    I_std_alpha0.append(np.std(I0_runs))

    V_inf_alpha1.append(np.mean(V1_runs))
    V_std_alpha1.append(np.std(V1_runs))

    I_inf_alpha1.append(np.mean(I1_runs))
    I_std_alpha1.append(np.std(I1_runs))


# ==============================
# PLOTS
# ==============================

fig, axs = plt.subplots(1, 2, figsize=(14,5))

# Colors (consistent)
c0 = 'tab:blue'
c1 = 'tab:orange'

# V_inf
axs[0].plot(anti_vax_range, V_inf_alpha0, label="alpha=0", color=c0)
axs[0].plot(anti_vax_range, V_inf_alpha1, label="alpha=1", color=c1)

axs[0].plot(anti_vax_range, np.array(V_inf_alpha0) + np.array(V_std_alpha0),
            linestyle='dotted', color=c0, alpha=0.5)
axs[0].plot(anti_vax_range, np.array(V_inf_alpha0) - np.array(V_std_alpha0),
            linestyle='dotted', color=c0, alpha=0.5)

axs[0].plot(anti_vax_range, np.array(V_inf_alpha1) + np.array(V_std_alpha1),
            linestyle='dotted', color=c1, alpha=0.5)
axs[0].plot(anti_vax_range, np.array(V_inf_alpha1) - np.array(V_std_alpha1),
            linestyle='dotted', color=c1, alpha=0.5)

axs[0].set_title("V_inf vs Anti-vax fraction")
axs[0].legend()
axs[0].grid(True)


# I_inf
axs[1].plot(anti_vax_range, I_inf_alpha0, label="alpha=0", color=c0)
axs[1].plot(anti_vax_range, I_inf_alpha1, label="alpha=1", color=c1)

axs[1].plot(anti_vax_range, np.array(I_inf_alpha0) + np.array(I_std_alpha0),
            linestyle='dotted', color=c0, alpha=0.5)
axs[1].plot(anti_vax_range, np.array(I_inf_alpha0) - np.array(I_std_alpha0),
            linestyle='dotted', color=c0, alpha=0.5)

axs[1].plot(anti_vax_range, np.array(I_inf_alpha1) + np.array(I_std_alpha1),
            linestyle='dotted', color=c1, alpha=0.5)
axs[1].plot(anti_vax_range, np.array(I_inf_alpha1) - np.array(I_std_alpha1),
            linestyle='dotted', color=c1, alpha=0.5)

axs[1].set_title("I_inf vs Anti-vax fraction")
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()


# optimize code
# check if there is command for seed realization

# plot distrbution graphs. for a q (let's say around 0.2) check the prob distribution for alpha =0,1 in both graphs. check does it form bell curve or bimodal
# do for 2 values of Ro- 2,5. and for each Ro run different realizations - 30,50