import torch
import torch.nn as nn
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

class CausalGraphLearning(nn.Module):
    def __init__(self, num_features, alpha=0.5, beta=0.1):
        """Causal graph learning module
        
        Parameters:
            num_features (int): Number of features
            feature_names (list): List of feature names for visualization
            alpha (float): Balance coefficient between static and dynamic weights
            beta (float): Dynamic weight update rate
        """
        super(CausalGraphLearning, self).__init__()
        self.num_features = num_features
        self.alpha = alpha
        self.beta = beta
        
        # Learnable static causal adjacency matrix
        self.static_adj = nn.Parameter(torch.rand(num_features, num_features))
        
        # Initialize dynamic attention weights
        self.register_buffer('dynamic_weights', torch.zeros(num_features, num_features))

    def initialize_with_dag(self, edges):
        """Initialize the causal graph structure using domain knowledge.
        
        Parameters:
            edges (list): List of edges, such as [(‘feature1’, ‘feature2’), ...]
        """
        # Create a DAG graph structure
        G = nx.DiGraph()
        G.add_nodes_from(range(self.num_features))
        
        # Convert edges to node indices
        edge_indices = []
        for src, dst in edges:
            src_idx = self.feature_names.index(src) if isinstance(src, str) else src
            dst_idx = self.feature_names.index(dst) if isinstance(dst, str) else dst
            edge_indices.append((src_idx, dst_idx))
        
        # Initialize static adjacency matrix
        with torch.no_grad():
            adj = torch.zeros_like(self.static_adj)
            for i, j in edge_indices:
                adj[i, j] = 1.0
            self.static_adj.data.copy_(adj)

    def forward(self, x):
        # cosine similarity
        norm_x = F.normalize(x, dim=-1)
        cos_sim = torch.matmul(norm_x, norm_x.transpose(-2, -1))
        
        # Update dynamic weights
        grad = torch.autograd.grad(self.static_adj.sum(), self.static_adj, create_graph=True)[0]
        self.dynamic_weights = (1 - self.beta) * self.dynamic_weights + \
                              self.beta * (self.alpha * grad + cos_sim)
        
        # Calculate final edge weights
        edge_weights = self.alpha * self.static_adj + (1 - self.alpha) * self.dynamic_weights
        return F.softmax(edge_weights, dim=-1)
    
    def causal_regularization(self, model_weights):
        """Calculate causal regularization term"""
        reg_loss = 0
        for w in model_weights:
            if len(w.shape) == 3:  # 3D weight matrix
                reg_loss += torch.sum(torch.abs(w) * (1 - self.static_adj))
        return reg_loss
    
    def visualize_causal_graph(self, feature_names):
        """Visualize causal graph structure"""
        adj = self.static_adj.detach().cpu().numpy()
        G = nx.DiGraph()
        
        for i, name in enumerate(feature_names):
            G.add_node(i, name=name)
            
        for i in range(self.num_features):
            for j in range(self.num_features):
                if adj[i,j] > 0.5: 
                    G.add_edge(i, j, weight=adj[i,j])
        
        pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=True, 
               labels={i: name for i, name in enumerate(feature_names)},
               node_color='skyblue', node_size=1500,
               edge_color='gray', width=1.5)
        plt.title("Learned Causal Graph")
        plt.show()