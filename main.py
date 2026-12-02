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

# def ant_colony(graph, num_ants, num_iterations, alpha=1.0, beta=2.0, evaporation_rate=0.9):
#     # Initialize pheromone levels

#     # Generate ants

#     # Construct bus routes

#     # Evaluate

#     # Update pheromones

#     # Return the best network

 # Load dataset
travel_time_matrix, demand_matrix = load_mandl1()

# Print travel time matrix
print("=== TRAVEL TIME MATRIX ===")
print(travel_time_matrix)

# Print demand matrix
print("\n=== DEMAND MATRIX ===")
print(demand_matrix)

# Validate dimensions
print("\n=== VALIDATION ===")
print("Travel time shape:", travel_time_matrix.shape)
print("Demand shape:", demand_matrix.shape)

print("Number of directed links:",
        (travel_time_matrix != float("inf")).sum() - 15)

print("Total demand:", demand_matrix.sum())