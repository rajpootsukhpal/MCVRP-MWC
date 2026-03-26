import copy
import math
import random
from collections import Counter


class ALNS_MCVRP_FULL:

    def __init__(self, data):

        # -------------------------
        # SETS
        # -------------------------
        self.V = data["V"]
        self.VC = data["VC"]
        self.VH = data["VH"]
        self.VD = data["VD"]
        self.VK = data["VK"]
        self.VL = data["VL"]
        self.VP = data["VP"]

        # -------------------------
        # PARAMETERS
        # -------------------------
        self.Q = data["Q"]
        self.QCAP = data["QCAP"]
        self.CMP = data["CMP"]
        self.D = data["D"]

        self.C = data["C"]
        self.E = data["E"]
        self.F = data["F"]

        self.Ta = data["Ta"]
        self.Tb = data["Tb"]

        self.ALPHA = data["ALPHA"]
        self.BETA = data["BETA"]
        self.GAMMA = data["GAMMA"]

        self.L1 = data["L1"]
        self.L2 = data["L2"]
        self.L3 = data["L3"]

        self.THETA = data["THETA"]

        self.DEPOTS = self.VC
        self.DISPOSALS = self.VD

        self.customer_load = {
            i: {
                l: sum(self.CMP[p, l] * self.Q[i, p] for p in self.VP)
                for l in self.VL
            }
            for i in self.VH
        }
        self.customer_total_demand = {
            i: sum(self.Q[i, p] for p in self.VP)
            for i in self.VH
        }

    # =========================================================
    # BASIC HELPERS
    # =========================================================
    def default_route(self):
        return []

    def empty_solution(self):
        return {k: self.default_route()[:] for k in self.VK}

    def route_customers(self, route):
        if len(route) <= 2:
            return []
        return route[1:-1]

    def served_customers(self, solution):
        customers = []
        for route in solution.values():
            customers.extend(self.route_customers(route))
        return customers

    def service_time(self, i):
        if i not in self.VH:
            return 0

        return sum(
            self.ALPHA + self.BETA * sum(self.CMP[p, l] * self.Q[i, p] for p in self.VP)
            for l in self.VL
        )

    def route_distance(self, route):
        if len(route) <= 2:
            return 0
        return sum(self.D[i, j] for i, j in zip(route[:-1], route[1:]))

    def route_travel_cost(self, route, k):
        if len(route) <= 2:
            return 0

        dist = self.route_distance(route)
        return (
            self.L1 * (self.F[k] + self.C[k] * dist)
            + self.L2 * (self.E[k] * dist)
        )

    def route_timing(self, route, k):
        if not route:
            return True, 0, 0

        if len(route) == 2:
            return False, float("inf"), float("inf")

        current_arc_time = self.Ta[route[0]]
        total_wait = 0

        for prev_node, node in zip(route[:-2], route[1:-1]):
            increment = self.GAMMA[k] * self.D[prev_node, node] + self.service_time(node)
            next_arc_time = max(math.ceil(current_arc_time + increment), self.Ta[node])

            if next_arc_time > self.Tb[node]:
                return False, float("inf"), next_arc_time

            total_wait += next_arc_time - current_arc_time - increment
            current_arc_time = next_arc_time

        last_customer = route[-2]
        if last_customer in self.VH and current_arc_time > self.Tb[last_customer]:
            return False, float("inf"), current_arc_time

        return True, total_wait, current_arc_time

    def route_cost(self, route, k):
        if not route:
            return 0

        feasible, wait, _ = self.route_timing(route, k)
        if not feasible:
            return float("inf")

        return self.route_travel_cost(route, k) + self.L3 * self.THETA * wait

    def solution_cost(self, solution):
        if not self.validate_solution(solution):
            return float("inf")
        return sum(self.route_cost(route, k) for k, route in solution.items())

    def best_route_for_customers(self, customers, k):
        if not customers:
            return self.default_route()[:]

        best_route = None
        best_cost = float("inf")

        for depot in self.DEPOTS:
            for disposal in self.DISPOSALS:
                route = [depot] + list(customers) + [disposal]
                if not self.route_feasible(route, k):
                    continue

                cost = self.route_cost(route, k)
                if cost < best_cost:
                    best_cost = cost
                    best_route = route

        return best_route

    def normalize_solution(self, solution):
        normalized = {}

        for k in self.VK:
            route = solution[k]
            customers = self.route_customers(route)
            best_route = self.best_route_for_customers(customers, k)
            if best_route is None:
                raise ValueError(f"Route for vehicle {k} is not feasible")
            normalized[k] = best_route

        return normalized

    # =========================================================
    # FEASIBILITY
    # =========================================================
    def route_feasible(self, route, k):
        if not route:
            return True

        if len(route) < 2:
            return False

        if route[0] not in self.DEPOTS or route[-1] not in self.DISPOSALS:
            return False

        if len(route) <= 2:
            return False

        for node in route[1:-1]:
            if node in self.VC or node in self.VD:
                return False

        load = {l: 0 for l in self.VL}

        for node in self.route_customers(route):
            for l in self.VL:
                load[l] += self.customer_load[node][l]
                if load[l] > self.QCAP[k, l]:
                    return False

        feasible, _, _ = self.route_timing(route, k)
        return feasible

    def validate_solution(self, solution):
        try:
            routes = {k: solution[k] for k in self.VK}
        except KeyError:
            return False

        seen = []

        for k in self.VK:
            route = routes[k]
            if not self.route_feasible(route, k):
                return False
            seen.extend(self.route_customers(route))

        counts = Counter(seen)
        return (
            set(seen) == set(self.VH)
            and all(counts[cust] == 1 for cust in self.VH)
        )

    # =========================================================
    # INSERTION LOGIC
    # =========================================================
    def insertion_options(self, solution, customer, noise=0):
        options = []

        for k in self.VK:
            current_route = solution[k]
            current_customers = self.route_customers(current_route)
            current_cost = self.route_cost(current_route, k)

            for pos in range(len(current_customers) + 1):
                trial_customers = (
                    current_customers[:pos]
                    + [customer]
                    + current_customers[pos:]
                )
                trial_route = self.best_route_for_customers(trial_customers, k)

                if trial_route is None:
                    continue

                delta = self.route_cost(trial_route, k) - current_cost
                noisy_delta = delta + random.uniform(0, noise)

                options.append({
                    "vehicle": k,
                    "route": trial_route,
                    "delta": delta,
                    "score": noisy_delta,
                })

        options.sort(key=lambda item: item["score"])
        return options

    def apply_insertion(self, solution, option):
        updated = copy.deepcopy(solution)
        updated[option["vehicle"]] = option["route"]
        return updated

    def greedy_repair(self, solution, removed, noise=0.0):
        sol = copy.deepcopy(solution)
        pending = list(removed)

        while pending:
            best_choice = None

            for customer in pending:
                options = self.insertion_options(sol, customer, noise=noise)
                if not options:
                    continue

                choice = dict(options[0])
                choice["customer"] = customer

                if best_choice is None or choice["score"] < best_choice["score"]:
                    best_choice = choice

            if best_choice is None:
                raise ValueError("Greedy repair could not reinsert all customers")

            sol = self.apply_insertion(sol, best_choice)
            pending.remove(best_choice["customer"])

        return self.normalize_solution(sol)

    def regret_repair(self, solution, removed, k_regret=2, noise=0.0):
        sol = copy.deepcopy(solution)
        pending = list(removed)

        while pending:
            best_customer = None
            best_option = None
            best_regret = -float("inf")
            best_delta = float("inf")

            for customer in pending:
                options = self.insertion_options(sol, customer, noise=noise)
                if not options:
                    continue

                top = options[:k_regret]
                if len(top) == 1:
                    regret = float("inf")
                else:
                    regret = sum(option["delta"] - top[0]["delta"] for option in top[1:])

                if (
                    regret > best_regret
                    or (math.isinf(regret) and best_option is None)
                    or (
                        regret == best_regret
                        and top[0]["delta"] < best_delta
                    )
                ):
                    best_customer = customer
                    best_option = top[0]
                    best_regret = regret
                    best_delta = top[0]["delta"]

            if best_option is None:
                raise ValueError("Regret repair could not reinsert all customers")

            option = dict(best_option)
            option["customer"] = best_customer
            sol = self.apply_insertion(sol, option)
            pending.remove(best_customer)

        return self.normalize_solution(sol)

    # =========================================================
    # INITIAL SOLUTION
    # =========================================================
    def initial_solution(self):
        orderings = [
            sorted(
                self.VH,
                key=lambda cust: (
                    self.customer_total_demand[cust],
                    max(self.customer_load[cust].values()),
                    -self.Tb[cust],
                ),
                reverse=True,
            ),
            sorted(self.VH, key=lambda cust: (self.Tb[cust], -self.customer_total_demand[cust])),
        ]

        builders = [
            lambda sol, customers: self.regret_repair(sol, customers, k_regret=2, noise=0.05),
            lambda sol, customers: self.regret_repair(sol, customers, k_regret=3, noise=0.10),
            lambda sol, customers: self.greedy_repair(sol, customers, noise=0.03),
        ]

        best_solution = None
        best_cost = float("inf")
        attempts = max(6, min(12, len(self.VH)))

        for attempt in range(attempts):
            if attempt < len(orderings):
                customers = orderings[attempt][:]
            else:
                customers = self.VH[:]
                random.shuffle(customers)

            for offset in range(len(builders)):
                builder = builders[(attempt + offset) % len(builders)]

                try:
                    candidate = builder(self.empty_solution(), customers)
                except ValueError:
                    continue

                if not self.validate_solution(candidate):
                    continue

                candidate_cost = self.solution_cost(candidate)
                if candidate_cost < best_cost:
                    best_solution = candidate
                    best_cost = candidate_cost

        if best_solution is None:
            raise ValueError("Could not build a feasible initial solution")

        return best_solution

    # =========================================================
    # CUSTOMER REMOVAL
    # =========================================================
    def remove_customers(self, solution, customers_to_remove):
        remove_set = set(customers_to_remove)
        updated = {}

        for k in self.VK:
            remaining = [
                cust for cust in self.route_customers(solution[k])
                if cust not in remove_set
            ]
            updated[k] = self.best_route_for_customers(remaining, k)

        return updated

    def relatedness(self, c1, c2, route_of):
        distance = self.D[c1, c2]
        demand_gap = abs(self.customer_total_demand[c1] - self.customer_total_demand[c2])
        time_gap = abs(self.Ta[c1] - self.Ta[c2]) + abs(self.Tb[c1] - self.Tb[c2])
        same_route_bonus = -5 if route_of.get(c1) == route_of.get(c2) else 0
        return distance + 0.7 * demand_gap + 0.2 * time_gap + same_route_bonus

    def random_destroy(self, solution, q):
        served = self.served_customers(solution)
        removed = random.sample(served, min(q, len(served)))
        return self.remove_customers(solution, removed), removed

    def shaw_destroy(self, solution, q):
        served = self.served_customers(solution)
        if not served:
            return copy.deepcopy(solution), []

        route_of = {}
        for k in self.VK:
            for customer in self.route_customers(solution[k]):
                route_of[customer] = k

        seed = random.choice(served)
        removed = [seed]

        while len(removed) < min(q, len(served)):
            remaining = [cust for cust in served if cust not in removed]
            remaining.sort(key=lambda cust: self.relatedness(seed, cust, route_of))
            index = min(len(remaining) - 1, int((random.random() ** 2) * len(remaining)))
            removed.append(remaining[index])

        return self.remove_customers(solution, removed), removed

    def worst_destroy(self, solution, q):
        served = self.served_customers(solution)
        if not served:
            return copy.deepcopy(solution), []

        current_cost = self.solution_cost(solution)
        scored = []

        for customer in served:
            reduced = self.remove_customers(solution, [customer])
            gain = current_cost - self.solution_cost(reduced)
            scored.append((gain, customer))

        scored.sort(reverse=True)

        removed = []
        pool = scored[:]

        while pool and len(removed) < min(q, len(served)):
            index = min(len(pool) - 1, int((random.random() ** 2) * len(pool)))
            _, customer = pool.pop(index)
            removed.append(customer)

        return self.remove_customers(solution, removed), removed

    def route_destroy(self, solution, q):
        non_empty = [
            (k, self.route_customers(solution[k]))
            for k in self.VK
            if self.route_customers(solution[k])
        ]

        if not non_empty:
            return copy.deepcopy(solution), []

        vehicle, customers = random.choice(non_empty)

        if len(customers) <= q:
            removed = customers[:]
        else:
            start = random.randint(0, len(customers) - q)
            removed = customers[start:start + q]

        return self.remove_customers(solution, removed), removed

    # =========================================================
    # LOCAL SEARCH
    # =========================================================
    def two_opt_route(self, route, k):
        customers = self.route_customers(route)
        best_route = route
        best_cost = self.route_cost(route, k)
        improved = True

        while improved and len(customers) >= 3:
            improved = False

            for i in range(len(customers) - 1):
                for j in range(i + 1, len(customers)):
                    trial_customers = (
                        customers[:i]
                        + list(reversed(customers[i:j + 1]))
                        + customers[j + 1:]
                    )
                    trial_route = self.best_route_for_customers(trial_customers, k)

                    if trial_route is None:
                        continue

                    trial_cost = self.route_cost(trial_route, k)
                    if trial_cost + 1e-9 < best_cost:
                        best_route = trial_route
                        best_cost = trial_cost
                        customers = self.route_customers(best_route)
                        improved = True
                        break

                if improved:
                    break

        return best_route

    def best_relocate_move(self, solution):
        current_cost = self.solution_cost(solution)
        best_solution = None
        best_cost = current_cost

        for from_k in self.VK:
            from_customers = self.route_customers(solution[from_k])

            for idx, customer in enumerate(from_customers):
                reduced = copy.deepcopy(solution)
                reduced_customers = from_customers[:idx] + from_customers[idx + 1:]
                reduced[from_k] = self.best_route_for_customers(reduced_customers, from_k)

                for to_k in self.VK:
                    target_customers = self.route_customers(reduced[to_k])

                    for pos in range(len(target_customers) + 1):
                        trial_customers = (
                            target_customers[:pos]
                            + [customer]
                            + target_customers[pos:]
                        )
                        trial_route = self.best_route_for_customers(trial_customers, to_k)

                        if trial_route is None:
                            continue

                        candidate = copy.deepcopy(reduced)
                        candidate[to_k] = trial_route

                        if not self.validate_solution(candidate):
                            continue

                        candidate_cost = self.solution_cost(candidate)
                        if candidate_cost + 1e-9 < best_cost:
                            best_solution = candidate
                            best_cost = candidate_cost

        return best_solution

    def best_swap_move(self, solution):
        current_cost = self.solution_cost(solution)
        best_solution = None
        best_cost = current_cost

        for index_a, k1 in enumerate(self.VK):
            customers_1 = self.route_customers(solution[k1])

            for k2 in self.VK[index_a + 1:]:
                customers_2 = self.route_customers(solution[k2])

                for i, c1 in enumerate(customers_1):
                    for j, c2 in enumerate(customers_2):
                        trial_1 = customers_1[:]
                        trial_2 = customers_2[:]
                        trial_1[i], trial_2[j] = c2, c1

                        route_1 = self.best_route_for_customers(trial_1, k1)
                        route_2 = self.best_route_for_customers(trial_2, k2)

                        if route_1 is None or route_2 is None:
                            continue

                        candidate = copy.deepcopy(solution)
                        candidate[k1] = route_1
                        candidate[k2] = route_2

                        if not self.validate_solution(candidate):
                            continue

                        candidate_cost = self.solution_cost(candidate)
                        if candidate_cost + 1e-9 < best_cost:
                            best_solution = candidate
                            best_cost = candidate_cost

        return best_solution

    def local_search(self, solution):
        current = self.normalize_solution(solution)
        improved = True

        while improved:
            improved = False

            for k in self.VK:
                improved_route = self.two_opt_route(current[k], k)
                if improved_route != current[k]:
                    candidate = copy.deepcopy(current)
                    candidate[k] = improved_route

                    if self.solution_cost(candidate) + 1e-9 < self.solution_cost(current):
                        current = candidate
                        improved = True

            relocate_candidate = self.best_relocate_move(current)
            if relocate_candidate is not None:
                current = self.normalize_solution(relocate_candidate)
                improved = True
                continue

            swap_candidate = self.best_swap_move(current)
            if swap_candidate is not None:
                current = self.normalize_solution(swap_candidate)
                improved = True

        return current

    # =========================================================
    # ALNS DRIVER
    # =========================================================
    def pick_operator(self, weights):
        names = list(weights.keys())
        total = sum(weights.values())
        draw = random.random() * total
        upto = 0

        for name in names:
            upto += weights[name]
            if upto >= draw:
                return name

        return names[-1]

    def update_weights(self, weights, scores, counts, reaction=0.25):
        updated = {}

        for name, weight in weights.items():
            if counts[name]:
                average_score = scores[name] / counts[name]
                updated[name] = (1 - reaction) * weight + reaction * average_score
            else:
                updated[name] = weight

            updated[name] = max(updated[name], 0.1)

        return updated

    def solve(self, iterations=2000):
        destroy_ops = {
            "random": self.random_destroy,
            "shaw": self.shaw_destroy,
            "worst": self.worst_destroy,
            "route": self.route_destroy,
        }
        repair_ops = {
            "greedy": lambda sol, removed: self.greedy_repair(sol, removed, noise=0.03),
            "regret": lambda sol, removed: self.regret_repair(sol, removed, k_regret=2, noise=0.02),
        }

        destroy_weights = {name: 1.0 for name in destroy_ops}
        repair_weights = {name: 1.0 for name in repair_ops}

        destroy_scores = {name: 0.0 for name in destroy_ops}
        repair_scores = {name: 0.0 for name in repair_ops}
        destroy_counts = {name: 0 for name in destroy_ops}
        repair_counts = {name: 0 for name in repair_ops}

        segment_length = 50
        max_remove = min(max(2, len(self.VH) // 2), max(1, len(self.VH) - 1))

        best_global = None
        best_cost = float("inf")

        restarts = 4 if len(self.VH) <= 30 else 1
        stagnation_limit = min(iterations, max(150, 25 * len(self.VH)))

        for _ in range(restarts):
            current = self.local_search(self.initial_solution())
            current_cost = self.solution_cost(current)
            restart_best_cost = current_cost
            stagnant_iterations = 0

            if current_cost < best_cost:
                best_global = copy.deepcopy(current)
                best_cost = current_cost

            temperature = max(1.0, current_cost * 0.12)

            for iteration in range(1, iterations + 1):
                remove_count = random.randint(1, max_remove)
                destroy_name = self.pick_operator(destroy_weights)
                repair_name = self.pick_operator(repair_weights)

                partial, removed = destroy_ops[destroy_name](current, remove_count)

                try:
                    candidate = repair_ops[repair_name](partial, removed)
                    if random.random() < 0.4:
                        candidate = self.local_search(candidate)
                    else:
                        candidate = self.normalize_solution(candidate)
                except ValueError:
                    continue

                if not self.validate_solution(candidate):
                    continue

                candidate_cost = self.solution_cost(candidate)
                previous_cost = current_cost
                delta = candidate_cost - current_cost
                accepted = False

                if delta <= 0 or random.random() < math.exp(-delta / max(temperature, 1e-6)):
                    current = candidate
                    current_cost = candidate_cost
                    accepted = True

                reward = 0
                if candidate_cost + 1e-9 < best_cost:
                    best_global = copy.deepcopy(candidate)
                    best_cost = candidate_cost
                    restart_best_cost = candidate_cost
                    stagnant_iterations = 0
                    reward = 8
                elif candidate_cost + 1e-9 < restart_best_cost:
                    restart_best_cost = candidate_cost
                    stagnant_iterations = 0
                    reward = 5
                elif candidate_cost + 1e-9 < previous_cost:
                    reward = 4
                elif accepted:
                    reward = 1
                    stagnant_iterations += 1
                else:
                    stagnant_iterations += 1

                destroy_scores[destroy_name] += reward
                repair_scores[repair_name] += reward
                destroy_counts[destroy_name] += 1
                repair_counts[repair_name] += 1

                if iteration % segment_length == 0:
                    destroy_weights = self.update_weights(
                        destroy_weights, destroy_scores, destroy_counts
                    )
                    repair_weights = self.update_weights(
                        repair_weights, repair_scores, repair_counts
                    )
                    destroy_scores = {name: 0.0 for name in destroy_ops}
                    repair_scores = {name: 0.0 for name in repair_ops}
                    destroy_counts = {name: 0 for name in destroy_ops}
                    repair_counts = {name: 0 for name in repair_ops}

                temperature *= 0.997

                if stagnant_iterations >= stagnation_limit:
                    break

        if best_global is None:
            raise ValueError("ALNS failed to build a feasible solution")

        return self.normalize_solution(best_global)
