import torch
import networkx as nx
import numpy as np
import copy
from Project_4.src.Grid_generator import generate_robust_grid

def simulate_cascade(data, G, target_node, tolerance=1.2):
    """
    Simulates load redistribution when a node fails.
    tolerance: multiplier of initial load a node can handle (e.g., 1.2 = 120%)
    """
    # 1. Setup Capacities (Nodes can handle 20% more than their initial random load)
    # We use data.x[:, 1] which is the 'load' feature from our builder
    initial_loads = data.x[:, 1].clone().numpy()
    capacities = initial_loads * tolerance
    current_loads = copy.deepcopy(initial_loads)
    
    active_nodes = set(range(data.num_nodes))
    failed_nodes = [target_node]
    active_nodes.remove(target_node)
    
    print(f"💥 Initial Failure at Station: {target_node}")
    
    # 2. Redistribution Loop
    new_failures = [target_node]
    steps = 0
    
    while new_failures and steps < 10:
        steps += 1
        current_step_failures = []
        
        for failed in new_failures:
            # Find active neighbors to take the load
            neighbors = [n for n in G.neighbors(failed) if n in active_nodes]
            if not neighbors:
                continue
                
            # Distribute failed node's load equally to neighbors
            load_per_neighbor = current_loads[failed] / len(neighbors)
            for n in neighbors:
                current_loads[n] += load_per_neighbor
                
                # Check for overload
                if current_loads[n] > capacities[n]:
                    current_step_failures.append(n)
        
        # Update system state
        for n in current_step_failures:
            if n in active_nodes:
                active_nodes.remove(n)
                failed_nodes.append(n)
        
        new_failures = current_step_failures
        if new_failures:
            print(f"  └─ Step {steps}: {len(new_failures)} more stations overloaded!")

    print(f"\n🛑 Cascade Halted. Total Failures: {len(failed_nodes)}")
    return failed_nodes

if __name__ == "__main__":
    # Load your grid
    data, G = generate_robust_grid(nodes=100)
    
    # Pick the highest-degree node (The "Hub") to see a major failure
    degrees = dict(G.degree())
    hub_node = max(degrees, key=degrees.get)
    
    failed_list = simulate_cascade(data, G, target_node=hub_node)