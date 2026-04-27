import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

# ==============================
# PARAMETERS (Fixed to match paper)
# ==============================

N = 1024                # Paper used N=1024
p_edge = 10 / N         # Paper used average degree <k> = 10

beta = 0.02             # THIS WAS THE CULPRIT! (Was 0.4)
tau_I = 10              # Paper used tau_I = 10
gamma = 1 / tau_I

a, b = 0.45, 0.3
c, d = 0.45, 0.002
e, f_par = 0.5, 0
g, h = 0.5, 0.2

I0_count = max(1, int(0.005 * N))  # 0.5% initial infection
Tmax = 140                         # Match paper's time axis

# ==============================
# FUNCTIONS
# ==============================

def compute_fp_fi(node, G, state, alpha, global_I, global_P, N):
    neigh = list(G.neighbors(node))
    k_j = len(neigh)
    
    if k_j == 0:
        return 0.0, 0.0

    k_p_j = sum(1 for n in neigh if state[n] in ["R", "V"])
    k_i_j = sum(1 for n in neigh if state[n] == "I")
    
    local_p = k_p_j / k_j
    local_i = k_i_j / k_j
    
    # Formula from the image
    f_p = alpha * (global_P / N) + (1 - alpha) * local_p
    f_i = alpha * (global_I / N) + (1 - alpha) * local_i

    return f_p, f_i

def vaccination_probability(node, G, state, alpha, global_I, global_P, N):
    f_p, f_i = compute_fp_fi(node, G, state, alpha, global_I, global_P, N)

    U_nv = a*f_p + b
    U_nn = c*f_p + d
    U_vn = e*f_i + f_par
    U_vv = g*f_i + h

    denom = (U_vv + U_nn - U_nv - U_vn)

    if abs(denom) < 1e-12:
        pj = 0.0
    else:
        pj = (U_nn - U_vn)/denom

    # Clamp bounds
    if pj < 0: pj = 0.0
    if pj > 1: pj = 1.0

    return pj

def run_gillespie(alpha_val):
    G = nx.erdos_renyi_graph(N, p_edge)
    state = {n: "S" for n in G.nodes()}

    for n in random.sample(list(G.nodes()), I0_count):
        state[n] = "I"

    S_hist, I_hist, R_hist, V_hist = [], [], [], []
    time_hist = []
    
    global_I = I0_count
    global_P = 0  # Protected count (V + R)
    
    t = 0
    while t < Tmax:
        infection_list = []
        recovery_list  = []
        vaccination_rates = {}

        for node in G.nodes():
            if state[node] == "S":
                infected_neighbors = sum(1 for nbr in G.neighbors(node) if state[nbr]=="I")
                if infected_neighbors > 0:
                    infection_list.append((node, infected_neighbors))

                pj = vaccination_probability(node, G, state, alpha_val, global_I, global_P, N)
                if pj > 0:
                    vaccination_rates[node] = pj 

            elif state[node] == "I":
                recovery_list.append(node)

        rate_inf = sum(beta * k for (_, k) in infection_list)
        rate_rec = gamma * len(recovery_list)
        rate_vac = sum(vaccination_rates.values())
        rate_total = rate_inf + rate_rec + rate_vac

        if rate_total == 0:
            # Fast forward to end of graph if epidemic dies early
            time_hist.append(Tmax)
            S_hist.append((N - global_I - global_P) / N)
            I_hist.append(global_I / N)
            R_hist.append(sum(1 for s in state.values() if s=="R") / N)
            V_hist.append(sum(1 for s in state.values() if s=="V") / N)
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
                    global_I += 1
                    break
        elif r < rate_inf + rate_rec:
            node = random.choice(recovery_list)
            state[node] = "R"
            global_I -= 1
            global_P += 1
        else:
            r2 = r - (rate_inf + rate_rec)
            acc = 0
            for node, rate in vaccination_rates.items():
                acc += rate
                if acc >= r2:
                    state[node] = "V"
                    global_P += 1
                    break

        time_hist.append(t)
        # Store as fractions to match the paper's Y-Axis
        S_hist.append((N - global_I - global_P) / N)
        I_hist.append(global_I / N)
        R_hist.append(sum(1 for s in state.values() if s=="R") / N)
        V_hist.append(sum(1 for s in state.values() if s=="V") / N)

    return time_hist, S_hist, I_hist, R_hist, V_hist

# ==============================
# PLOTTING
# ==============================
results = {}
for alpha in [0, 1]:
    results[alpha] = run_gillespie(alpha)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for i, alpha_val in enumerate([0, 1]):
    t_hist, S, I, R, V = results[alpha_val]
    ax = axes[i]
    
    # Styled to match the paper's aesthetic
    ax.plot(t_hist, S, label="Susceptible", color='#2077B4', marker='d', markevery=max(1, len(t_hist)//20), linewidth=2)
    ax.plot(t_hist, I, label="Infected", color='#D62728', marker='v', markevery=max(1, len(t_hist)//20), linewidth=2)
    ax.plot(t_hist, R, label="Recovered", color='#2CA02C', marker='s', markevery=max(1, len(t_hist)//20), linewidth=2)
    ax.plot(t_hist, V, label="Vaccinated", color='#E3B21E', marker='o', markevery=max(1, len(t_hist)//20), linewidth=2)
    
    ax.set_xlabel("time")
    if i == 0:
        ax.set_ylabel("frac. pop.")
    
    ax.text(0.85, 0.15, f"$\\alpha={alpha_val}$", transform=ax.transAxes, fontsize=14)
    if i == 0: 
        ax.legend(loc='center right', frameon=False)

plt.tight_layout()
plt.show()