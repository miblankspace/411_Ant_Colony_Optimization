import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_mandl1
from data_loader import load_mumford0
import heapq
"""
Ant Colony Optimization (ACO) algorithm for bus route optimization. 

Objective:
Optimize a transit network (aka, generate a set of bus routes) to minimize:

    Current optimization:
    1. F1: Maximize demand-weighted travel-time performance score

    F1 evaluates how much longer passenger journeys take using the transit network determined compared to the shortest possible travel
    time possible on the graph (see section 4.3.1 in the paper - F1(r) Calculation)

    Future extensions:
    2. F2: Maximize demand satisfaction through direct routes and routes requiring one or two transfers (see 4.3.2)
    3. F3: Minimize unsatisfied passenger demand (see 4.3.3)
    4. F4: Minimize operating costs (our own extension)

Constraints:
- A stop cannot appear twice in the same route
- Fixed number of routes
- Maximum route length (number of stops per route)
- Valid connections between stops (i.e. edges in the graph)
- A network must cover all stops (every stop must be included in at least one route)

"""

# When testing with mumford0, set NUM_ROUTES = 12, L_MIN = 2, L_MAX = 15, NUM_ANTS = 20 or 30?, NUM_ITERATIONS = 10 or more
'''
#For testing with mandl1, set
NUM_ROUTES = 4
L_MIN = 3
L_MAX = 8
NUM_ANTS = 10
NUM_ITERATIONS = 10
'''
NUM_ROUTES = 12
L_MIN = 2
L_MAX = 15
NUM_ANTS = 20
NUM_ITERATIONS = 10

# Load dataset
#travel_time_matrix, demand_matrix = load_mandl1()
travel_time_matrix, demand_matrix = load_mumford0()

'''
Parameters

Graph: The transit network graph (represented as a matrix) with travel time (weight) and valid connections (direction)
Demand: The demand matrix that shows demand of origin-destination pairs
Alpha: Weight of pheromone influence (pheromone: historical influence)
Beta: Weight of heuristic influence (heuristic: current most desirable option - least travel time)

Ant: Each ant represents a complete candidate network (set of K routes)
'''
def ant_colony(graph, demand, K, L_max, L_min, num_ants, num_iterations, alpha=1.0, beta=2.0, evaporation_rate=0.9):

    shortest_times = calculate_shortest_times(graph)

    # Initialize pheromone matrix
    feasible = np.isfinite(graph)
    np.fill_diagonal(feasible, False)
    pheromones = np.where(feasible, 1.0, 0.0)

    # Store best solution found
    best_network = None
    best_score = -np.inf

    best_scores_over_time = []  # Track best scores for plotting

    # Iterate
    for iteration in range(num_iterations):
        colony = []
        scores = []

        # Each ant constructs one candidate network
        for _ in range(num_ants):
            network = construct_network(graph, pheromones, K, L_max, L_min, alpha, beta)

            if network is None: # fallback if no feasible network is constructed
                # print("No feasible network constructed. Skipping this ant.")
                continue

            # Evaluate the network
            score = evaluate_objective(network, graph, demand, shortest_times)

            colony.append(network)
            scores.append(score)

            # Update global best solution
            if score > best_score:
                best_score = score
                best_network = network

        # Evaporate pheromones
        pheromones *= (1 - evaporation_rate)

        # Deposit pheromones from all ants
        for network, score in zip(colony, scores):
            pheromones = update_pheromones(pheromones, network, score)

        # Store best score found so far
        best_scores_over_time.append(best_score)

    return best_network, best_score, best_scores_over_time

def update_pheromones(pheromones, network, score):
    # Deposit pheromones on edges used by the network
    Q = 0.01 # affects how much pheromone is deposited -> affects how strongly successful networks influence future iterations (can change)
    deposit = Q * score # maximizing

    for route in network:
        for k in range(len(route) - 1):
            i = route[k]
            j = route[k + 1]

            pheromones[i, j] += deposit
    return pheromones

def construct_network(graph, pheromones, K, L_max, L_min, alpha, beta):
    for attempt in range(100): # Limit number of attempts to construct a feasible network
        network = []
        previous_stops = set()

        route_count = 0
        route_attempts = 0

        while route_count < K and route_attempts < 100:
            route_attempts += 1
            rv = np.random.choice([True, False])
            desired_length = np.random.randint(L_min, L_max + 1) if rv else L_max

            route = construct_route(graph, pheromones, list(previous_stops),desired_length, alpha, beta)

            if route is not None: # If a valid route was constructed
                network.append(route)
                previous_stops.update(route)
                route_count += 1

        if route_count < K:
            # print("Could not construct all routes. Regenerating network.")
            continue

        if feasibility_check(network, graph):
            # print("Feasible network constructed.")
            return network

        # print(f"Attempt {attempt + 1}: Infeasible network. Regenerating.")

    return None

def feasibility_check(network, graph):
    # Check whether all stops are covered
    num_stops = graph.shape[0]
    covered_stops = set()

    for route in network:
        covered_stops.update(route)

    return covered_stops == set(range(num_stops))

def make_small_change(network, graph): # this is what i was talking about (step 5b in doc)
    pass

def construct_route(graph, pheromones, previous_stops, desired_length, alpha, beta):
    # Select starting stop
    if len(previous_stops) == 0:
        start = np.random.randint(0, graph.shape[0])
    else:
        start = np.random.choice(previous_stops) # Choose a stop from the previous routes to start the new route
    route = [start]

    # Construct route until desired length is reached
    while len(route) < desired_length:
        current_stop = route[-1]
        neighbours = find_neighbours(graph, current_stop, route, previous_stops)

        if len(neighbours) == 0: # If no viable neighbours
            route.reverse() # Reverse: try extending from the other end of the route
            current_stop = route[-1]
            neighbours = find_neighbours(graph, current_stop, route, previous_stops)

            if len(neighbours) == 0: # If still no viable neighbours
                # print("Route incomplete. Discarding route.")
                return None

            # print("Reversed route:", [s + 1 for s in route])

        # Select next stop based on probabilities
        probabilities = calculate_probabilities(graph, pheromones, current_stop, neighbours, alpha, beta)

        # print(f"\nCurrent stop: {current_stop + 1}")

        # for neighbour, probability in zip(neighbours, probabilities):
        #     print(
        #         f"Neighbour: {neighbour + 1}, "
        #         f"Travel time: {graph[current_stop, neighbour]}, "
        #         f"Pheromone: {pheromones[current_stop, neighbour]}, "
        #         f"Heuristic: {1 / graph[current_stop, neighbour]:.4f}, "
        #         f"Probability: {probability:.4f}"
        #     )

        next_stop = np.random.choice(neighbours, p=probabilities) # Probabilities influence how likely each neighbour is to be chosen
        # print(f"Selected next stop: {next_stop + 1}")
        route.append(next_stop)

    return route

def calculate_probabilities(graph, pheromones, current_stop, neighbours, alpha, beta):
    # Calculate probabilities for each neighbour based on pheromone and heuristic information
    tau_weighted = np.power(pheromones[current_stop, neighbours], alpha)
    eta_weighted = np.power(1.0 / graph[current_stop, neighbours], beta)
    probabilities = tau_weighted * eta_weighted
    probabilities /= np.sum(probabilities)

    return probabilities

def find_neighbours(graph, current_stop, route, previous_stops):
    # Find directly connected neighbours
    neighbours = np.where(np.isfinite(graph[current_stop]))[0]

    # Prioritize stops not visited in previous routes or the current route
    unvisited_neighbours = [n for n in neighbours if n not in route and n not in previous_stops]

    # If none are available, allow stops visited in previous routes
    if len(unvisited_neighbours) == 0:
        unvisited_neighbours = [n for n in neighbours if n not in route]

    return unvisited_neighbours

def evaluate_objective(network, graph, demand_matrix, shortest_times):
    # TO DO - Expand to include F2, F3, F4
    # F1 is maximize, so the entire objective is maximize for now. if want to minimize, then -weight * F1
    # Evaluate individual objective functions
    f1 = evaluate_f1(network, graph, demand_matrix, shortest_times)
    f2, f3 = evaluate_f2_f3(network, demand_matrix)

    # Combine objectives using weights from the paper
    w1 = 2.0
    w2 = 1.0
    w3 = 1.0

    fitness = w1 * f1 + w2 * f2 + w3 * f3
    return fitness

#F1: demand-weighted travel-time performance score
def evaluate_f1(network, graph, demand_matrix, shortest_times):

    weighted_score = 0
    total_demand = 0

    # meaning if .shape is (3, 2), returns (3,)
    num_stops = graph.shape[0]

    # Iterate through every origin-destination pair
    for i in range(num_stops):
        for j in range(num_stops):

            demand = demand_matrix[i, j]

            # Skip pairs with no demand and trips from a stop to itself
            if i == j or demand == 0:
                continue

            # Calculate direct in-vehicle travel time
            ivt = calculate_direct_ivt(network, graph, i, j)

            # Skip OD pairs that are not directly served -> currently does not affect score, TO DO (transfers)
            if not np.isfinite(ivt):
                continue

            detour = ivt - shortest_times[i, j]

            # Research paper-defined constants
            x_m = 20
            k1 = 10
            beta1 = -0.5

            # Convert detour into a performance score, based on paper
            if 0 <= detour <= x_m:
                score = beta1 * detour + k1
            else:
                score = 0

            # Accumulate demand-weighted score
            weighted_score += demand * score
            total_demand += demand

    if total_demand == 0:
        return 0

    # Return demand-weighted average score
    return weighted_score / total_demand

def evaluate_f2_f3(network, demand_matrix):
    num_stops = demand_matrix.shape[0]
    K = len(network)
    route_sets = [set(route) for route in network]
    
    # constants from paper
    a = 1.0
    b = 0.5
    c = 0.25

    k2 = 10 # upper bound of F2 (same as F1)
    alpha2 = a #all demand direct -> d_t = a
    beta2 = k2/alpha2 #lower bound from paper

    # constants for f3
    k3 = 10 # upper bound of F3 (same as F2 and F1)
    beta3 = -k3 # lower bound from paper

    #Route graph
    route_dist = np.full((K, K), np.inf)
    for i in range(K):
        route_dist[i, i] = 0
        for j in range(i + 1, K):
            if route_sets[i] & route_sets[j]:  # If routes share a stop
                route_dist[i, j] = 1
                route_dist[j, i] = 1

    # Floyd-Warshall algorithm to find shortest paths between routes
    for m in range(K):
        for i in range(K):
            for j in range(K):
                if route_dist[i, m] + route_dist[m, j] < route_dist[i, j]:
                    route_dist[i, j] = route_dist[i, m] + route_dist[m, j]
    
    # which routes serve each stop
    routes_at = [[k for k in range(K) if stop in route_sets[k]] for stop in range(num_stops)]

    # put each OD pair into one of the 3 categories (direct, 1 transfer, 2 transfers)
    total_demand = 0
    demand_by_transfers = {0: 0, 1: 0, 2: 0}

    for i in range(num_stops):
        for j in range(num_stops):
            demand = demand_matrix[i, j]

            if i == j or demand == 0:
                continue

            total_demand += demand #unserved pairs will be counted in the denominator of F2


            # Find the minimum number of transfers needed
            transfers = min((route_dist[k1][k2] for k1 in routes_at[i] for k2 in routes_at[j]), default=np.inf,
            )

            if transfers <= 2:
                demand_by_transfers[transfers] += demand

    # catch edge case so that we don't divide by zero in next step
    if total_demand == 0:
            return 0, 0

    #shares of demand served by each transfer category
    d0 = demand_by_transfers[0] / total_demand
    d1 = demand_by_transfers[1] / total_demand
    d2 = demand_by_transfers[2] / total_demand

    # get d_T for F2
    d_T = a * d0 + b * d1 + c * d2 

    #find d_un for F3
    d_un = 1 - (d0 + d1 + d2)

    F2 = beta2 * d_T
    F3 = beta3 * d_un+ k3
   
    return F2, F3


def calculate_direct_ivt(network, graph, origin, destination):
    # Helper for evaluating f1
    # Calculate the shortest direct in-vehicle travel time between two stops
    # DOES NOT ACCOUNT FOR TRANSFERS YET - TO DO (ONLY CONSIDERS DIRECT ROUTES)
    min_time = np.inf

    for route in network:
        if origin in route and destination in route:
            i = route.index(origin)
            j = route.index(destination)

            start = min(i, j)
            end = max(i, j)

            travel_time = sum(graph[route[k], route[k + 1]] for k in range(start, end)) # Add up times of every edge

            min_time = min(min_time, travel_time)

    return min_time

def calculate_shortest_times(graph):
    # Calculate the shortest possible travel time between every pair of stops using Dijkstra's algorithm
    # Uh I used AI for this lol bc I can't DSA
    # graph.shape returns size of matrix e.g. (3, 2). graph.shape[0] returns graph.len (length of row)
    num_stops = graph.shape[0]
    shortest_times = np.full((num_stops, num_stops), np.inf)

    for source in range(num_stops):
        distances = shortest_times[source]
        distances[source] = 0

        queue = [(0, source)]

        while queue:
            current_time, current = heapq.heappop(queue)

            if current_time > distances[current]:
                continue

            for neighbour in np.where(np.isfinite(graph[current]))[0]:
                new_time = current_time + graph[current, neighbour]

                if new_time < distances[neighbour]:
                    distances[neighbour] = new_time
                    heapq.heappush(queue, (new_time, neighbour))

    return shortest_times

# run
best_network, best_score, best_scores_over_time = ant_colony(travel_time_matrix, demand_matrix, NUM_ROUTES, L_MAX, L_MIN, NUM_ANTS, NUM_ITERATIONS)
print("\nBest Network:")
for i, route in enumerate(best_network):
    print(f"Route {i + 1} stops: {[int(stop + 1) for stop in route]}")

print(f"\nBest Score: {best_score:.4f}") # f1 out of 10, * 2 (weight) = out of 20, so best score is 20.0 currently, but change after implement f2, f3, f4

# Plot convergence of best score over iterations
plt.plot(range(1, len(best_scores_over_time) + 1), best_scores_over_time)
plt.xlabel("Iteration")
plt.ylabel("Best Score So Far")
plt.title("ACO Convergence")
plt.show()