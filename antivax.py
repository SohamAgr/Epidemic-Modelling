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

# General Public Utilities
a, b = 0.45, 0.3
c, d = 0.45, 0.002
e, f_par = 0.5, 0
g, h = 0.5, 0.2

# CORRECTED Anti-Vax Utilities ("Zero Fear" Model)
# They do not perceive infection (fi) as a threat, so e and g are 0.
# The denominator remains -0.098, but the numerator stays heavily positive, 
# resulting in a negative probability that correctly clamps to 0.0.
a_av, b_av = 0.45, 0.3   
c_av, d_av = 0.45, 0.002   
e_av, f_par_av = 0.0, 0     # Changed from 0.5 to 0.0
g_av, h_av = 0.0, 0.2       # Changed from 0.5 to 0.0

I0_count = max(1, int(0.005 * N))  
Tmax = 140                         
anti_vax_frac = .05

# ==============================
# FUNCTIONS
# ==============================

def compute_fp_fi(node, G, state, alpha, global_I, N):
    neigh = list(G.neighbors(node))
    k_j = len(neigh)
    
    if k_j == 0:
        return 0.0, 0.0

    k_p_j = sum(1 for n in neigh if state[n] in ["R", "V"])
    k_i_j = sum(1 for n in neigh if state[n] == "I")
    
    f_p = k_p_j / k_j   
    local_i = k_i_j / k_j
    f_i = alpha * (global_I / N) + (1 - alpha) * local_i

    return f_p, f_i

def vaccination_probability(node, G, state, alpha, global_I, N, is_anti_vax):
    f_p, f_i = compute_fp_fi(node, G, state, alpha, global_I, N)

    if is_anti_vax:
        U_nv = a_av*f_p + b_av
        U_nn = c_av*f_p + d_av
        U_vn = e_av*f_i + f_par_av
        U_vv = g_av*f_i + h_av
    else:
        U_nv = a*f_p + b
        U_nn = c*f_p + d
        U_vn = e*f_i + f_par
        U_vv = g*f_i + h

    denom = (U_vv + U_nn - U_nv - U_vn)

    if abs(denom) < 1e-12:
        pj = 0.0
    else:
        pj = (U_nn - U_vn)/denom

    return max(0.0, min(1.0, pj))

def run_gillespie(alpha_val):
    G = nx.erdos_renyi_graph(N, p_edge)
    state = {n: "S" for n in G.nodes()}

    anti_vax_count = int(anti_vax_frac * N)
    anti_vax_nodes = set(random.sample(list(G.nodes()), anti_vax_count))

    global_I = 0
    for n in random.sample(list(G.nodes()), I0_count):
        state[n] = "I"
        global_I += 1
            
    global_R = 0
    global_V = 0
    
    time_hist = [0.0]
    S_hist = [1.0 - I0_count/N]
    I_hist = [global_I/N]
    R_hist = [0.0]
    V_hist = [0.0]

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

                is_anti_vax = node in anti_vax_nodes
                pj = vaccination_probability(node, G, state, alpha_val, global_I, N, is_anti_vax)
                
                if pj > 0:
                    vaccination_rates[node] = pj 

            elif state[node] == "I":
                recovery_list.append(node)

        rate_inf = sum(beta * k for (_, k) in infection_list)
        rate_rec = gamma * len(recovery_list)
        rate_vac = sum(vaccination_rates.values())
        rate_total = rate_inf + rate_rec + rate_vac

        if rate_total == 0:
            time_hist.append(Tmax)
            S_hist.append(1.0 - (global_I + global_R + global_V) / N)
            I_hist.append(global_I / N)
            R_hist.append(global_R / N)
            V_hist.append(global_V / N)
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
            global_R += 1
        else:
            r2 = r - (rate_inf + rate_rec)
            acc = 0
            for node, rate in vaccination_rates.items():
                acc += rate
                if acc >= r2:
                    state[node] = "V"
                    global_V += 1
                    break

        time_hist.append(t)
        S_hist.append(1.0 - (global_I + global_R + global_V) / N)
        I_hist.append(global_I / N)
        R_hist.append(global_R / N)
        V_hist.append(global_V / N)

    return time_hist, S_hist, I_hist, R_hist, V_hist

def get_valid_simulation(alpha_val):
    attempts = 0
    while attempts < 20:
        t_hist, S, I, R, V = run_gillespie(alpha_val)
        if (R[-1] + V[-1]) > 0.10:
            return t_hist, S, I, R, V
        attempts += 1
    return t_hist, S, I, R, V 

# ==============================
# PLOTTING
# ==============================
results = {}
print("Simulating networks with 5% Anti-Vax nodes...")
for alpha in [0, 1]:
    results[alpha] = get_valid_simulation(alpha)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for i, alpha_val in enumerate([0, 1]):
    t_hist, S, I, R, V = results[alpha_val]
    ax = axes[i]
    
    ax.plot(t_hist, S, label="Susceptible", color='#2077B4', linewidth=2.5)
    ax.plot(t_hist, I, label="Infected", color='#D62728', linewidth=2.5)
    ax.plot(t_hist, R, label="Recovered", color='#2CA02C', linewidth=2.5)
    ax.plot(t_hist, V, label="Vaccinated", color='#E3B21E', linewidth=2.5)
    
    ax.set_xlabel("time")
    ax.set_xlim(0, 140)
    ax.set_ylim(-0.05, 1.05)
    if i == 0:
        ax.set_ylabel("frac. pop.")
    
    ax.text(0.85, 0.15, f"$\\alpha={alpha_val}$", transform=ax.transAxes, fontsize=14)
    if i == 0: 
        ax.legend(loc='center right', frameon=False)

plt.tight_layout()
plt.show()


#check a+b> etc parameters are satisfied for anti vax
# make graphs for Vinf and Iinf against fraction of anti vax for alpha =0, 1
# for Vinf once they are vaccinated they remain but I inf once they are infected they can recover, so still need to count them - can use Iinf = Rinf - Vinf
# so 4 more graphs
# put function for R0 - how fast disease spreads - beta <k>/gamma
# put results on ppt and share with ma'am


#I inf = integ I(t)dt - total infection over time - area under curve
# didnt use Rinf - Vinf as vaccinated people never recover?