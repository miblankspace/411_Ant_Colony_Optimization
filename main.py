import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_mandl1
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

"""

NUM_ROUTES = 4
L_MIN = 3
L_MAX = 8
NUM_ANTS = 10
NUM_ITERATIONS = 10

# Load dataset
travel_time_matrix, demand_matrix = load_mandl1()

'''
Parameters

Graph: The transit network graph (represented as a matrix) with travel time (weight) and valid connections (direction)
Demand: The demand matrix that shows demand of origin-destination pairs
Alpha: Weight of pheromone influence (pheromone: historical influence)
Beta: Weight of heuristic influence (heuristic: current most desirable option - least travel time)

Ant: Each ant represents a candidate route for that iteration.
'''
def ant_colony(graph, demand, K, L_max, L_min, num_ants, num_iterations, alpha=1.0, beta=2.0, evaporation_rate=0.9):
    
    # Initialize pheromone matrix
    feasible = np.isfinite(travel_time_matrix)
    np.fill_diagonal(feasible, False)
    pheromones = np.where(feasible, 1.0, 0.0)

    # Generate ants
    # ants = [[] for _ in range(num_ants)]

    # # Construct bus routes (each ant)
    # for ant in ants:
    #     # Construct one candidate network
    #     print("to do")

        # Iterate
    network = construct_network(graph, pheromones, K, L_max, L_min, alpha, beta)
    
    for i, route in enumerate(network):
        print(f"Route {i + 1}: {route}")
        print(f"Length: {len(route)}")
        

    # Evaluate

    # Update pheromones

    # Return the best network

def construct_network(graph, pheromones, K, L_max, L_min, alpha, beta):
    network = []
    previous_stops = set()

    route_count = 0

    while route_count < K:
        rv = np.random.choice([True, False])
        desired_length = np.random.randint(L_min, L_max + 1) if rv else L_max

        route = construct_route(graph, pheromones, list(previous_stops),desired_length, alpha, beta)

        if route is not None: # If a valid route was constructed
            network.append(route)
            previous_stops.update(route)
            route_count += 1

    return network

def feasibility_check(graph):
    # Determine whether all stops in the original network are included in the route sets
    print("to do")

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
        neighbours = find_neighbours(graph, current_stop, route)

        if len(neighbours) == 0: # If no viable neighbours
            route.reverse() # Reverse: try extending from the other end of the route
            current_stop = route[-1]
            neighbours = find_neighbours(graph, current_stop, route)

            if len(neighbours) == 0: # If still no viable neighbours
                print("Route incomplete. Discarding route.")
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

def find_neighbours(graph, current_stop, route):
    # Find directly connected, unvisited neighbours
    neighbours = np.where(np.isfinite(graph[current_stop]))[0] # array of indices of directly connected stops
    neighbours = [n for n in neighbours if n not in route] # unvisisted in current route
    return neighbours

def evaluate_objective():
    print("to do")

#F1: demand-weighted travel-time performance score
def evaluate_f1():
    print("to do")

# run
ant_colony(travel_time_matrix, demand_matrix, NUM_ROUTES, L_MAX, L_MIN, NUM_ANTS, NUM_ITERATIONS)