import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.loader import DataLoader
from Project_4.src.Grid_generator import generate_robust_grid
from Project_4.src.cascade_sim import simulate_cascade

# 1. DATASET GENERATION
def create_training_data(nodes=100):
    print("🚀 Generating Training Dataset (100 Scenarios)...")
    data, G = generate_robust_grid(nodes=nodes)
    dataset = []

    for i in range(nodes):
        # Run simulation for EACH station as the starting failure point
        failed_nodes = simulate_cascade(data, G, target_node=i)
        
        # Create a new label vector for this specific scenario
        # 1 = Node will fail in the cascade, 0 = Node stays safe
        y_scenario = torch.zeros(nodes, dtype=torch.long)
        y_scenario[failed_nodes] = 1
        
        # Clone original data but with scenario-specific labels
        scenario_data = data.clone()
        scenario_data.y = y_scenario
        dataset.append(scenario_data)
        
    return dataset

# 2. GNN MODEL DEFINITION (RTX 5060 Optimized)
class GridRiskGNN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        # Layer 1: Aggregates features from immediate neighbors
        self.conv1 = GCNConv(in_channels, hidden_channels)
        # Layer 2: Deepens the "receptive field" of the grid
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv2(x, edge_index)
        return x

# 3. TRAINING EXECUTION
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader = create_training_data(nodes=100)
    
    model = GridRiskGNN(in_channels=3, hidden_channels=32, out_channels=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    print(f"\n🧠 Training on {device}...")
    model.train()
    for epoch in range(1, 51):
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch:02d} | Avg Loss: {total_loss/len(train_loader):.4f}")

    # Save the "Brain" for your portfolio
    torch.save(model.state_dict(), "smart_grid_model.pth")
    print("\n✅ Model Saved as 'smart_grid_model.pth'")