import pandas as pd
import numpy as np

def load_mandl1():
    links = pd.read_csv("data/mandl1/mandl1_links.txt")
    demand = pd.read_csv("data/mandl1/mandl1_demand.txt")

    NUM_STOPS = 15

    # Initialize matrices
    travel_time_matrix = np.full((NUM_STOPS, NUM_STOPS), np.inf)
    demand_matrix = np.zeros((NUM_STOPS, NUM_STOPS))

    # Travel time matrix
    np.fill_diagonal(travel_time_matrix, 0) # 0 time same stop

    for _, row in links.iterrows(): # fill in
        i = int(row["from"]) - 1
        j = int(row["to"]) - 1
        travel_time_matrix[i, j] = row["travel_time"]

    # Demand matrix
    for _, row in demand.iterrows():
        i = int(row["from"]) - 1
        j = int(row["to"]) - 1
        demand_matrix[i, j] = row["demand"]

    return travel_time_matrix, demand_matrix


def load_mumford0():
    links = pd.read_csv("data/mumford0/mumford0_links.txt")
    demand = pd.read_csv("data/mumford0/mumford0_demand.txt")

    NUM_STOPS = 30

    # Initialize matrices
    travel_time_matrix = np.full((NUM_STOPS, NUM_STOPS), np.inf)
    demand_matrix = np.zeros((NUM_STOPS, NUM_STOPS))

    # Travel time matrix
    np.fill_diagonal(travel_time_matrix, 0) # 0 time same stop

    for _, row in links.iterrows():
        i = int(row["from"]) - 1
        j = int(row["to"]) - 1
        travel_time_matrix[i, j] = row["travel_time"]

    # Demand matrix
    for _, row in demand.iterrows():
        i = int(row["from"]) - 1
        j = int(row["to"]) - 1
        demand_matrix[i, j] = row["demand"]

    return travel_time_matrix, demand_matrix