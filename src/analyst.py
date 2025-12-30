import torch
import networkx as nx
import matplotlib.pyplot as plt
from Project_4.src.Grid_generator import generate_robust_grid
from Project_4.src.gnn_trainer import GridRiskGNN

# 1. LOAD THE BRAIN
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GridRiskGNN(in_channels=3, hidden_channels=32, out_channels=2).to(device)
model.load_state_dict(torch.load("smart_grid_model.pth"))
model.eval()

# 2. GENERATE A NEW "TEST" CITY GRID
print("🌍 Generating a new test city grid...")
data, G = generate_robust_grid(nodes=100)
data = data.to(device)

# 3. PREDICT RISK
with torch.no_grad():
    logits = model(data.x, data.edge_index)
    # Convert logits to probabilities using Softmax
    probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

# 4. VISUALIZE THE "RISK HEATMAP"
plt.figure(figsize=(12, 8))
pos = nx.spring_layout(G, seed=42)

# We use the 'OrRd' (Orange-Red) colormap to show danger zones
nodes = nx.draw_networkx_nodes(
    G, pos, 
    node_size=100, 
    node_color=probs, 
    cmap=plt.cm.OrRd,
    alpha=0.8
)

nx.draw_networkx_edges(G, pos, alpha=0.3)
plt.colorbar(nodes, label='Probability of Cascading Failure')
plt.title("Blackwell Smart Grid: AI Failure Prediction Heatmap")

# Save results for your portfolio/Tableau
import pandas as pd
results_df = pd.DataFrame({'node_id': range(len(probs)), 'risk_score': probs})
results_df.to_csv('grid_risk_analysis.csv', index=False)

print("✅ Analysis Complete! Heatmap generated and data saved to 'grid_risk_analysis.csv'.")
plt.show()