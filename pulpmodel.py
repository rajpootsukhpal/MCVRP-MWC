import pulp
import itertools

# -----------------------------
# SETS
# -----------------------------
V = list(range(1, 11))                  # Nodes
VC = [1, 2]                              # Depots
VH = [3, 4, 5, 6, 7, 8]                  # Customers
VD = [9, 10]                             # Disposal

VK = [1, 2, 3]                           # Vehicles
VL = [1, 2]                              # Compartments
VP = [1, 2]                              # Waste types

# -----------------------------
# DATA
# -----------------------------

# Demand Q(I,P)
Q = {
    (1,1):0,(1,2):0,(2,1):0,(2,2):0,
    (3,1):8,(3,2):7,(4,1):10,(4,2):8,
    (5,1):9,(5,2):8,(6,1):2,(6,2):1,
    (7,1):3,(7,2):2,(8,1):5,(8,2):4,
    (9,1):0,(9,2):0,(10,1):0,(10,2):0
}

# Distance matrix D
D_matrix = [
[0,12,11,7,10,10,9,8,6,12],
[12,0,8,5,9,12,14,16,17,22],
[11,8,0,9,15,17,8,18,14,22],
[7,5,9,0,7,9,11,12,12,17],
[10,9,15,7,0,3,17,7,15,18],
[10,12,17,9,3,0,18,6,15,15],
[9,14,8,11,17,18,0,11,8,16],
[8,16,18,12,7,6,11,0,11,11],
[6,17,14,12,15,15,8,11,0,10],
[12,22,22,17,18,15,16,11,10,0]
]

D = {(i+1,j+1): D_matrix[i][j] for i in range(10) for j in range(10)}

# Capacity QCAP(K,L)
QCAP = {
    (1,1):25,(1,2):20,
    (2,1):30,(2,2):25,
    (3,1):20,(3,2):15
}

# Compatibility CMP(P,L)
CMP = {
    (1,1):1,(1,2):0,
    (2,1):0,(2,2):1
}

# Costs
C = {1:1.2, 2:1.0, 3:0.9}
E = {1:0.12, 2:0.15, 3:0.13}
F = {1:50, 2:60, 3:45}
GAMMA = {1:1.0, 2:0.9, 3:1.1}

Ta = {i:0 for i in V}
Tb = {1:60,2:60,3:50,4:50,5:50,6:50,7:50,8:50,9:60,10:60}

ALPHA = 0.5
BETA = 0.1
THETA = 1.0

L1, L2, L3 = 0.3, 0.3, 0.4
BIGM = 200

# -----------------------------
# MODEL
# -----------------------------
model = pulp.LpProblem("MCVRP", pulp.LpMinimize)

# -----------------------------
# VARIABLES
# -----------------------------
X = pulp.LpVariable.dicts("X", (V,V,VK), 0, 1, pulp.LpBinary)
Y = pulp.LpVariable.dicts("Y", (V,V,VK,VL), 0)
U = pulp.LpVariable.dicts("U", (V,VK), 0, 1, pulp.LpBinary)
T = pulp.LpVariable.dicts("T", (V,V,VK), 0, None, pulp.LpInteger)
WT = pulp.LpVariable.dicts("WT", (V,VK), 0)

Tau = {}
ST = {}

# -----------------------------
# PRECOMPUTE ST and Tau
# -----------------------------
for i in V:
    ST[i] = sum(ALPHA + BETA * sum(CMP[p,l]*Q[i,p] for p in VP) for l in VL)

for i,j,k in itertools.product(V,V,VK):
    Tau[(i,j,k)] = GAMMA[k] * D[i,j]

# -----------------------------
# OBJECTIVE
# -----------------------------
model += (
    L1 * (
        pulp.lpSum(F[k]*U[i][k] for i in VC for k in VK) +
        pulp.lpSum(C[k]*D[i,j]*X[i][j][k] for i,j,k in itertools.product(V,V,VK))
    )
    +
    L2 * (
        pulp.lpSum(E[k]*D[i,j]*X[i][j][k] for i,j,k in itertools.product(V,V,VK))
    )
    +
    L3 * (
        pulp.lpSum(THETA*WT[j][k] for j in VH for k in VK)
    )
)

# -----------------------------
# C1 FORBIDDEN ARCS
# -----------------------------
for i in V:
    for k in VK:
        model += X[i][i][k] == 0

for i in VC:
    for j in VC:
        if i != j:
            for k in VK:
                model += X[i][j][k] == 0

for i in VD:
    for j in VD:
        if i != j:
            for k in VK:
                model += X[i][j][k] == 0

for i in VC:
    for j in VD:
        for k in VK:
            model += X[i][j][k] == 0

for i in VD:
    for j in V:
        for k in VK:
            model += X[i][j][k] == 0

for i in VH:
    for j in VC:
        for k in VK:
            model += X[i][j][k] == 0

# -----------------------------
# C2 Depot departure
# -----------------------------
for i in VC:
    for k in VK:
        model += pulp.lpSum(X[i][j][k] for j in V) == U[i][k]

# -----------------------------
# C3 Disposal arrival
# -----------------------------
for h in VD:
    for k in VK:
        model += pulp.lpSum(X[j][h][k] for j in V) == U[h][k]

# -----------------------------
# C4 Balance
# -----------------------------
for k in VK:
    model += pulp.lpSum(U[i][k] for i in VC) == pulp.lpSum(U[h][k] for h in VD)

# -----------------------------
# C5 One route per vehicle
# -----------------------------
for k in VK:
    model += pulp.lpSum(U[i][k] for i in VC) <= 1

# -----------------------------
# C6 Each customer visited once
# -----------------------------
for j in VH:
    model += pulp.lpSum(X[i][j][k] for i in V if i != j for k in VK) == 1

# -----------------------------
# C7 Flow balance
# -----------------------------
for j in VH:
    for k in VK:
        model += pulp.lpSum(X[i][j][k] for i in V) == pulp.lpSum(X[j][i][k] for i in V)

# -----------------------------
# C8 Load balance
# -----------------------------
for j in VH:
    for l in VL:
        model += (
            pulp.lpSum(Y[j][i][k][l] for i in V for k in VK)
            -
            pulp.lpSum(Y[i][j][k][l] for i in V for k in VK)
            ==
            sum(CMP[p,l]*Q[j,p] for p in VP)
        )

# -----------------------------
# C9 Lower bound load
# -----------------------------
for i,j,k,l,p in itertools.product(V,V,VK,VL,VP):
    model += Y[i][j][k][l] >= CMP[p,l]*Q[i,p]*X[i][j][k]

# -----------------------------
# C10 Capacity
# -----------------------------
for i,j,k,l,p in itertools.product(V,V,VK,VL,VP):
    model += Y[i][j][k][l] <= (QCAP[k,l] - CMP[p,l]*Q[j,p]) * X[i][j][k]

# -----------------------------
# C13 Depot time init
# -----------------------------
for i in VC:
    for j in V:
        for k in VK:
            model += T[i][j][k] == Ta[i]*X[i][j][k]

# -----------------------------
# C14 Time propagation
# -----------------------------
for j in VH:
    for k in VK:
        model += (
            pulp.lpSum(T[j][i][k] for i in V)
            - pulp.lpSum(T[i][j][k] for i in V)
            >=
            pulp.lpSum((Tau[i,j,k]+ST[j])*X[i][j][k] for i in V)
            - BIGM*(1 - pulp.lpSum(X[i][j][k] for i in V))
            + WT[j][k]
        )

        model += (
            pulp.lpSum(T[j][i][k] for i in V)
            - pulp.lpSum(T[i][j][k] for i in V)
            <=
            pulp.lpSum((Tau[i,j,k]+ST[j])*X[i][j][k] for i in V)
            + BIGM*(1 - pulp.lpSum(X[i][j][k] for i in V))
            + WT[j][k]
        )

# -----------------------------
# C15 Time windows
# -----------------------------
for i,j,k in itertools.product(V,V,VK):
    model += Ta[i]*X[i][j][k] <= T[i][j][k]
    model += T[i][j][k] <= Tb[i]*X[i][j][k]

# -----------------------------
# C16 Waiting time
# -----------------------------
for j in VH:
    for k in VK:
        model += WT[j][k] >= 0

for i in V:
    if i not in VH:
        for k in VK:
            model += WT[i][k] == 0

# -----------------------------
# SOLVE
# -----------------------------
model.solve(pulp.PULP_CBC_CMD(msg=1))

print("Status:", pulp.LpStatus[model.status])
print("Objective:", pulp.value(model.objective))