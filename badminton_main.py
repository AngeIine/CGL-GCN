import pandas as pd
import numpy as np
import networkx as nx
import torch
import math
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

le_name = LabelEncoder()
le_position = LabelEncoder()
le_first = LabelEncoder()
le_score = LabelEncoder()
le_ball_speed = LabelEncoder()

class MultiHeadAttention(nn.Module):
    def __init__(self, in_features, out_features, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.num_heads = num_heads
        self.in_features = in_features
        self.out_features = out_features
        
        self.q_linear = nn.Linear(in_features, out_features * num_heads, bias=False)
        self.k_linear = nn.Linear(in_features, out_features * num_heads, bias=False)
        self.v_linear = nn.Linear(in_features, out_features * num_heads, bias=False)
        self.fc_out = nn.Linear(out_features * num_heads, out_features, bias=False)

        nn.init.xavier_uniform_(self.q_linear.weight)
        nn.init.xavier_uniform_(self.k_linear.weight)
        nn.init.xavier_uniform_(self.v_linear.weight)
        nn.init.xavier_uniform_(self.fc_out.weight)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        q = self.q_linear(q).view(batch_size, -1, self.num_heads, self.out_features).transpose(1, 2)
        k = self.k_linear(k).view(batch_size, -1, self.num_heads, self.out_features).transpose(1, 2)
        v = self.v_linear(v).view(batch_size, -1, self.num_heads, self.out_features).transpose(1, 2)

        energy = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.out_features)
        
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)

        attention = torch.softmax(energy, dim=-1)

        x = torch.matmul(attention, v).transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.out_features)

        x = self.fc_out(x)
        return x

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super(GCNLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, x, adj):
        support = self.linear(x)
        output = torch.matmul(adj, support)
        return output
    
    def get_weights(self):
        """Obtain the weights of the linear layer"""
        return self.linear.weight.data.cpu().numpy()

class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim_score, output_dim_action):
        super(GCN, self).__init__()
        # Stage 1: Action prediction
        self.gcn1_action = GCNLayer(input_dim, hidden_dim)
        self.gcn2_action = GCNLayer(hidden_dim, output_dim_action)
        # Stage 2: Score Prediction
        self.gcn1_score = GCNLayer(input_dim + output_dim_action, hidden_dim)
        self.gcn2_score = GCNLayer(hidden_dim, output_dim_score)

    def forward(self, x, adj):
        # Stage 1: Action prediction
        x_action = F.relu(self.gcn1_action(x, adj))
        action_out = F.log_softmax(self.gcn2_action(x_action, adj), dim=2)
        
        # Concatenate the action prediction results with the original features
        x_score = torch.cat([x, action_out], dim=2)

        # Stage 2: Score Prediction
        x_score = F.relu(self.gcn1_score(x_score, adj))
        score_out = torch.sigmoid(self.gcn2_score(x_score, adj))
        
        return score_out, action_out

# Constructing graph structures and adjacency matrices
def build_graph(features, labels_score, labels_action, sequence_length=1):
    edge_index = []
    for i in range(len(features) - sequence_length):
        for j in range(1, sequence_length + 1):
            edge_index.append([i, i + j])
    
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    num_nodes = len(features)
    adj = torch.zeros((num_nodes, num_nodes))
    if adj.shape == torch.Size([1, 1]):
        adj[0, 0] = 1
    else:
        adj[edge_index[0], edge_index[1]] = 1
    
    graph_data = {
        'x': torch.tensor(features, dtype=torch.float),
        'adj': adj,
        'y_score': torch.tensor(labels_score, dtype=torch.float).unsqueeze(1),
        'y_action': torch.tensor(labels_action, dtype=torch.long)  # Ensure that ‘y_action’ is one-dimensional
    }

    return graph_data

def build_causal_graph(feature_cols):
    """
    Construct a directed acyclic graph (DAG) and return its adjacency matrix.
    
    :param feature_cols: List of feature column names
    :return: Adjacency matrix of the DAG
    """
    G = nx.DiGraph()
    for col in feature_cols:
        G.add_node(col)
    
    # Add edges based on domain knowledge 
    edges = [
        ('position', 'first'),
        ('first', 'score'),
        ('score', 'ball_speed')
    ]
    
    G.add_edges_from(edges)
    
    dag_adj_matrix = nx.to_numpy_array(G, nodelist=feature_cols, dtype=int)
    
    return dag_adj_matrix

def prepare_features(df, feature_cols, label_cols, le_position, le_score, le_ball_speed):
    required_cols = feature_cols + [label_cols['name'], label_cols['score']] + ['position']
    df_cleaned = df[required_cols].dropna()
    if df_cleaned.empty:
        raise ValueError("The DataFrame is empty after dropping NaN values.")   

    if 'position' not in df_cleaned.columns:
        raise ValueError("The 'position' column is missing from the DataFrame.")
    
    features = df_cleaned[feature_cols].values
    labels_score = df_cleaned[label_cols['score']].values
    labels_action = df_cleaned[label_cols['name']].values

    le_position.fit(df_cleaned['position'].values)
    position_encoded = le_position.transform(df_cleaned['position'].values)
    score_encoded = df_cleaned['score'].values
    ball_speed_encoded = df_cleaned['ball_speed'].values
    
    features = np.column_stack((position_encoded, score_encoded, ball_speed_encoded))
    
    scaler = StandardScaler()
    numerical_features = scaler.fit_transform(features)
    features = numerical_features
    
    le_action = LabelEncoder()
    labels_action_encoded = le_action.fit_transform(labels_action)
    
    return features, labels_score, labels_action_encoded, le_action.classes_, le_position, le_score, le_ball_speed

def load_and_build_sequences(file_paths, feature_cols, label_cols):
    data_frames = [pd.read_csv(f) for f in file_paths]
    df = pd.concat(data_frames, ignore_index=True)
    
    sequences = []
    current_sequence = []

    for _, row in df.iterrows():
        if row[label_cols['score']] == 1 and current_sequence:
            sequences.append(pd.DataFrame(current_sequence))
            current_sequence = []  

        current_sequence.append(row.to_dict())
    
    if current_sequence:  
        sequences.append(pd.DataFrame(current_sequence))

    return sequences

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

feature_cols = ['ball_speed']
label_cols = {'name': 'name', 'position': 'position', 'score': 'score', 'first': 'first'}

train_sequences = load_and_build_sequences(train_file_paths, 
                                           feature_cols=feature_cols,
                                           label_cols=label_cols)
test_sequences = load_and_build_sequences([test_file_path], 
                                          feature_cols=feature_cols,
                                          label_cols=label_cols)


train_graphs = []
all_actions = set()  

for seq in train_sequences:
    try:
        features, labels_score, labels_action,_, le_position, le_score, le_ball_speed = prepare_features(seq, feature_cols, label_cols, 
                                                                                            le_position, le_score, le_ball_speed)
        all_actions.update(labels_action) 
        train_graphs.append(build_graph(features, labels_score, labels_action))
    except ValueError as e:
        print(f"Error preparing training features: {e}")

test_graphs = []
for seq in test_sequences:
    try:
        features, labels_score, labels_action, *_ = prepare_features(seq, feature_cols, label_cols, 
                                                                              le_position, le_score, le_ball_speed)
        all_actions.update(labels_action)  
        test_graphs.append(build_graph(features, labels_score, labels_action))
    except ValueError as e:
        print(f"Error preparing test features: {e}")

output_dim_action = len(all_actions) 

train_loader = DataLoader(train_graphs, batch_size=1, shuffle=True)
test_loader = DataLoader(test_graphs, batch_size=1, shuffle=False)

# Initialize the model, loss function, and optimizer
input_dim = train_graphs[0]['x'].shape[1]  # Feature dimension
hidden_dim = 16  # Hidden layer dimension
output_dim_score = 2  # Score prediction output dimension

model = GCN(input_dim, hidden_dim, output_dim_score, output_dim_action).to(device)

criterion_score = torch.nn.CrossEntropyLoss()
criterion_action = torch.nn.NLLLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

def causal_loss(model, batch, device, dag_adj_matrix, original_feature_indices, lambda_causal=0.001):
    score_pred, action_pred = model(batch['x'].to(device), batch['adj'].to(device))

    loss_score = criterion_score(score_pred.squeeze(), batch['y_score'].squeeze().long().to(device))
    loss_action = criterion_action(action_pred.view(-1, action_pred.size(-1)), batch['y_action'].view(-1).to(device))
    original_loss = loss_score + loss_action
    
    # Add causal constraint loss
    # Change gcn1 to gcn1_action
    weights = model.gcn1_action.get_weights()[:, original_feature_indices]  # (hidden_dim, original_input_dim)

    assert dag_adj_matrix.shape == (len(original_feature_indices), len(original_feature_indices)), "DAG adjacency matrix dimensions do not match original feature dimensions."

    expanded_dag_adj_matrix = np.repeat(dag_adj_matrix[np.newaxis, :, :], weights.shape[0], axis=0)  # (hidden_dim, original_input_dim, original_input_dim)
    
    # Calculate causal constraint terms: if there is no edge from i to j in the DAG, then penalise weights[i,j]
    causal_penalty = np.sum(np.abs(weights[:, :, np.newaxis]) * (1 - expanded_dag_adj_matrix))  
    total_loss = original_loss + lambda_causal * causal_penalty
    
    return total_loss

def train(model, data_loader, optimizer, device, dag_adj_matrix, original_feature_indices, lambda_causal=0.01):
    model.train()
    total_loss = 0
    
    for batch in data_loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        
        optimizer.zero_grad()
        
        loss = causal_loss(model, batch, device, dag_adj_matrix, original_feature_indices, lambda_causal)

        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(data_loader)

def test(model, data_loader, device):
    model.eval()
    correct_scores = 0
    correct_actions = 0
    total_scores = 0
    total_actions = 0

    with torch.no_grad():
        for batch in data_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            score_pred, action_pred = model(batch['x'], batch['adj'])

            predictions_score = torch.argmax(score_pred, dim=2)
            label_score = batch['y_score'].squeeze().long()  
            correct_scores += (predictions_score == label_score).sum().item()
            total_scores += label_score.numel()

            predictions_action = torch.argmax(action_pred, dim=2)
            label_action = batch['y_action']
            correct_actions += (predictions_action == label_action).sum().item()
            total_actions += label_action.numel()

    score_acc = correct_scores / total_scores
    action_acc = correct_actions / total_actions
    print(f"Score accuracy: {score_acc:.4f}, Action accuracy: {action_acc:.4f}")

    return score_acc, action_acc

train_losses = []
score_accuracies = []
action_accuracies = []

feature_cols = ['ball_speed']
label_cols = {'name': 'name', 'position': 'position', 'score': 'score', 'first': 'first'}
dag_adj_matrix = build_causal_graph(feature_cols)

original_feature_indices = list(range(len(feature_cols)))  

assert dag_adj_matrix.shape == (len(original_feature_indices), len(original_feature_indices)), "DAG adjacency matrix dimensions do not match original feature dimensions."

num_epochs = 200
for epoch in range(num_epochs):
    loss = train(model, train_loader, optimizer, device, dag_adj_matrix, original_feature_indices, lambda_causal=0.01)
    print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}')
    
    score_acc, action_acc = test(model, test_loader, device)

    train_losses.append(loss)
    score_accuracies.append(score_acc)
    action_accuracies.append(action_acc)

plt.figure(figsize=(12, 5))

# Loss plot
plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Training Loss')
plt.title('Training Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(score_accuracies, label='Score Accuracy', color='blue')
plt.plot(action_accuracies, label='Action Accuracy', color='red')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()
