from data import *
from alns import *
if __name__ == "__main__":

    solver = ALNS_MCVRP_FULL(data)

    best_solution = solver.solve(iterations=5000)

    print("\n===== BEST SOLUTION =====")
    for k, route in best_solution.items():
        print(f"Vehicle {k}: {route}")

    print("\nTotal Cost:", solver.solution_cost(best_solution))