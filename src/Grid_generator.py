import networkx as nx
import torch
from torch_geometric.data import Data
import numpy as np
import matplotlib.pyplot as plt

def generate_robust_grid(nodes=100):
    """
    Generates a synthetic power grid topology.
    Nodes = Substations
    Edges = High-voltage transmission lines
    """
    # Create a Scale-Free Graph (Infrastructure Model)
    # Each new node connects to 2 existing nodes
    G = nx.barabasi_albert_graph(nodes, 2)
    
    # Initialize features: [Voltage, Load, Temperature]
    node_features = []
    labels = []
    
    for i in range(nodes):
        # Normal Operating Conditions (Standardized)
        voltage = np.random.normal(1.0, 0.05) # ~1.0 pu (per unit)
        load = np.random.uniform(0.1, 0.7)    # 10% to 70% capacity
        temp = 20.0 + (load * 15)            # Heat based on load
        
        # Inject Anomaly: Let's sabotage node 42 and its neighbors
        if i == 42 or i in list(G.neighbors(42)):
            # "Cascading failure" symptoms
            voltage = 1.5 if i == 42 else 1.3
            load = 0.95
            temp = 90.0
            labels.append(1) # Anomaly Detected
        else:
            labels.append(0) # Normal
            
        node_features.append([voltage, load, temp])

    # Convert for PyTorch Geometric
    x = torch.tensor(node_features, dtype=torch.float)
    y = torch.tensor(labels, dtype=torch.long)
    
    # Edge Index (The "Wiring" of the graph)
    edge_index = torch.tensor(list(G.edges), dtype=torch.long).t().contiguous()
    
    data = Data(x=x, edge_index=edge_index, y=y)
    
    print(f"✅ Grid Generated: {nodes} Stations, {len(G.edges)} Connections.")
    print(f"⚠️ Anomalous Stations Flagged: {sum(labels)}")
    
    return data, G

if __name__ == "__main__":
    data, G = generate_robust_grid()
    
    # Visualize the Grid
    plt.figure(figsize=(10, 7))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, node_size=50, node_color=data.y, cmap=plt.cm.RdYlGn_r, with_labels=False)
    plt.title("Smart Grid Topology (Green=Safe, Red=Anomaly)")
    plt.show()