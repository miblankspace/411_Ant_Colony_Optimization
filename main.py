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
MAX_ROUTE_LENGTH = 8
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
def ant_colony(graph, demand, K, L_max, num_ants, num_iterations, alpha=1.0, beta=2.0, evaporation_rate=0.9):
    
    # Initialize pheromone matrix
    feasible = np.isfinite(travel_time_matrix)
    np.fill_diagonal(feasible, False)
    pheromones = np.where(feasible, 1.0, 0.0)

    # Generate ants
    ants = [[] for _ in range(num_ants)]

    # Construct bus routes (each ant)
    for ant in ants:
        # Initiate first stop
        start = np.random.randint(0, graph.shape[0])
        route = [start]

        # Iterate

        

    # Evaluate

    # Update pheromones

    # Return the best network

def evaluate_objective():
    print("to do")

#F1: demand-weighted travel-time performance score
def evaluate_f1():
    print("to do")

# run
ant_colony(travel_time_matrix, demand_matrix, NUM_ROUTES, MAX_ROUTE_LENGTH, NUM_ANTS, NUM_ITERATIONS)