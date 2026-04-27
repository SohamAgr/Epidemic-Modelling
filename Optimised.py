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

R0_target = 4.5
k_mean = p_edge * (N - 1)
beta = R0_target * gamma / k_mean

print("Using fixed R0 =", R0_target)
print("Computed beta =", beta)

# Payoffs
a, b = 0.45, 0.3
c, d = 0.45, 0.002
e, f_par = 0.5, 0
g, h = 0.5, 0.2

I0_count = max(1, int(0.005 * N))
Tmax = 140

inv_N = 1.0 / N


# ==============================
# INTEGRATION
# ==============================

def compute_I_inf(time_hist, I_hist):
    return np.trapz(I_hist, time_hist)


# ==============================
# FAST GILLESPIE
# ==============================

def run_gillespie_on_graph(G, alpha_val, anti_vax_frac):

    neighbors = [list(G.neighbors(i)) for i in range(N)]
    degree = [len(neighbors[i]) for i in range(N)]

    state = ["S"] * N
    infected_count = [0] * N
    protected_count = [0] * N

    is_antivax = [False] * N
    for n in random.sample(range(N), int(anti_vax_frac * N)):
        is_antivax[n] = True

    infected_nodes = set()
    global_I = 0

    for n in random.sample(range(N), I0_count):
        state[n] = "I"
        infected_nodes.add(n)
        global_I += 1

    for node in infected_nodes:
        for nbr in neighbors[node]:
            infected_count[nbr] += 1

    S_active = set()
    for node in range(N):
        if state[node] == "S" and infected_count[node] > 0:
            S_active.add(node)

    global_V = 0
    global_R = 0

    time_hist = [0.0]
    I_hist = [global_I * inv_N]
    V_hist = [0.0]

    t = 0

    while t < Tmax:

        infection_nodes = []
        inf_rates = []
        vaccination_nodes = []
        vac_rates = []
        recovery_nodes = list(infected_nodes)

        global_i = global_I * inv_N

        for node in S_active:

            k = degree[node]
            if k == 0:
                continue

            inf_nbrs = infected_count[node]

            infection_nodes.append(node)
            inf_rates.append(beta * inf_nbrs)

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
                    pj = max(0.0, min(1.0, pj))

                    vaccination_nodes.append(node)
                    vac_rates.append(pj)

        rate_inf = sum(inf_rates)
        rate_vac = sum(vac_rates)
        rate_rec = gamma * len(recovery_nodes)

        rate_total = rate_inf + rate_vac + rate_rec

        if rate_total == 0:
            break

        dt = -np.log(np.random.rand()) / rate_total
        t += dt

        r = random.random() * rate_total

        if r < rate_inf:
            r_local = random.random() * rate_inf
            running = 0
            for i, rate in enumerate(inf_rates):
                running += rate
                if running >= r_local:
                    node = infection_nodes[i]
                    break

            if state[node] == "S":
                state[node] = "I"
                global_I += 1
                infected_nodes.add(node)
                S_active.discard(node)

                for nbr in neighbors[node]:
                    infected_count[nbr] += 1
                    if state[nbr] == "S":
                        S_active.add(nbr)

        elif r < rate_inf + rate_vac:
            r_local = random.random() * rate_vac
            running = 0
            for i, rate in enumerate(vac_rates):
                running += rate
                if running >= r_local:
                    node = vaccination_nodes[i]
                    break

            if state[node] == "S":
                state[node] = "V"
                global_V += 1
                S_active.discard(node)

                for nbr in neighbors[node]:
                    protected_count[nbr] += 1

        else:
            node = random.choice(recovery_nodes)

            if state[node] == "I":
                state[node] = "R"
                global_I -= 1
                global_R += 1
                infected_nodes.remove(node)

                for nbr in neighbors[node]:
                    infected_count[nbr] -= 1
                    if state[nbr] == "S" and infected_count[nbr] == 0:
                        S_active.discard(nbr)

        time_hist.append(t)
        I_hist.append(global_I * inv_N)
        V_hist.append(global_V * inv_N)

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

print("Running simulation...")

for q in anti_vax_range:

    V0_runs, I0_runs = [], []
    V1_runs, I1_runs = [], []

    for run in range(runs_per_q):

        G = nx.erdos_renyi_graph(N, p_edge, seed=run)

        t, I, V = run_gillespie_on_graph(G, 0, q)
        V0_runs.append(V[-1])
        I0_runs.append(compute_I_inf(t, I))

        t, I, V = run_gillespie_on_graph(G, 1, q)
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
# DISTRIBUTION DATA (q = 0.2)
# ==============================

q_test = 0.2
runs_dist = 200

V0_dist, V1_dist = [], []
I0_dist, I1_dist = [], []

for run in range(runs_dist):

    G = nx.erdos_renyi_graph(N, p_edge, seed=run)

    t, I, V = run_gillespie_on_graph(G, 0, q_test)
    V0_dist.append(V[-1])
    I0_dist.append(compute_I_inf(t, I))

    t, I, V = run_gillespie_on_graph(G, 1, q_test)
    V1_dist.append(V[-1])
    I1_dist.append(compute_I_inf(t, I))


# ==============================
# COMBINED PLOTS (2x2 GRID)
# ==============================

fig, axs = plt.subplots(2, 2, figsize=(14,10))

c0 = 'tab:blue'
c1 = 'tab:orange'

# ---- V_inf (top-left) ----
axs[0,0].plot(anti_vax_range, V_inf_alpha0, label="alpha=0", color=c0)
axs[0,0].plot(anti_vax_range, V_inf_alpha1, label="alpha=1", color=c1)

axs[0,0].plot(anti_vax_range, np.array(V_inf_alpha0)+np.array(V_std_alpha0),
              linestyle='dotted', color=c0, alpha=0.4)
axs[0,0].plot(anti_vax_range, np.array(V_inf_alpha0)-np.array(V_std_alpha0),
              linestyle='dotted', color=c0, alpha=0.4)

axs[0,0].plot(anti_vax_range, np.array(V_inf_alpha1)+np.array(V_std_alpha1),
              linestyle='dotted', color=c1, alpha=0.4)
axs[0,0].plot(anti_vax_range, np.array(V_inf_alpha1)-np.array(V_std_alpha1),
              linestyle='dotted', color=c1, alpha=0.4)

axs[0,0].set_title("V_inf vs Anti-vax fraction")
axs[0,0].legend()
axs[0,0].grid(True)

# ---- I_inf (top-right) ----
axs[0,1].plot(anti_vax_range, I_inf_alpha0, label="alpha=0", color=c0)
axs[0,1].plot(anti_vax_range, I_inf_alpha1, label="alpha=1", color=c1)

axs[0,1].plot(anti_vax_range, np.array(I_inf_alpha0)+np.array(I_std_alpha0),
              linestyle='dotted', color=c0, alpha=0.4)
axs[0,1].plot(anti_vax_range, np.array(I_inf_alpha0)-np.array(I_std_alpha0),
              linestyle='dotted', color=c0, alpha=0.4)

axs[0,1].plot(anti_vax_range, np.array(I_inf_alpha1)+np.array(I_std_alpha1),
              linestyle='dotted', color=c1, alpha=0.4)
axs[0,1].plot(anti_vax_range, np.array(I_inf_alpha1)-np.array(I_std_alpha1),
              linestyle='dotted', color=c1, alpha=0.4)

axs[0,1].set_title("I_inf vs Anti-vax fraction")
axs[0,1].legend()
axs[0,1].grid(True)

# ---- V_inf distribution (bottom-left) ----
axs[1,0].hist(V0_dist, bins=25, alpha=0.5, density=True, label="alpha=0", color=c0)
axs[1,0].hist(V1_dist, bins=25, alpha=0.5, density=True, label="alpha=1", color=c1)

axs[1,0].set_title("Distribution of V_inf (q = 0.2)")
axs[1,0].legend()
axs[1,0].grid(True)

# ---- I_inf distribution (bottom-right) ----
axs[1,1].hist(I0_dist, bins=25, alpha=0.5, density=True, label="alpha=0", color=c0)
axs[1,1].hist(I1_dist, bins=25, alpha=0.5, density=True, label="alpha=1", color=c1)

axs[1,1].set_title("Distribution of I_inf (q = 0.2)")
axs[1,1].legend()
axs[1,1].grid(True)

plt.tight_layout()
plt.show()

# check phase transition @ Ro = 3..then check