import torch
import numpy as np
import networkx as nx
from torch.utils.data import Dataset

class GraphBuilder:
    def __init__(self, sequence_length=5):
        self.sequence_length = sequence_length
        
    def build_temporal_graph(self, features, labels_score, labels_action):
        """Build temporal graph structure"""
        num_nodes = len(features)
        
        # Build time adjacency matrix
        adj = torch.zeros((num_nodes, num_nodes))
        for i in range(num_nodes):
            for j in range(i+1, min(i+self.sequence_length+1, num_nodes)):
                adj[i,j] = 1  # Unidirectional connection
        
        # Build graph data structure
        graph_data = {
            'x': torch.tensor(features, dtype=torch.float),
            'adj': adj,
            'y_score': torch.tensor(labels_score, dtype=torch.float).unsqueeze(1),
            'y_action': torch.tensor(labels_action, dtype=torch.long)
        }
        return graph_data
    
    def build_spatial_graph(self, features, causal_adj=None):
        """Build spatial graph structure"""
        num_nodes = len(features)
        
        # If no causal adjacency matrix is provided, construct a fully connected graph.
        if causal_adj is None:
            adj = torch.ones((num_nodes, num_nodes)) - torch.eye(num_nodes)
        else:
            adj = causal_adj
            
        return adj
    
    def visualize_graph(self, features, adj):
        """Visualize graph structure"""
        G = nx.DiGraph()
        num_nodes = len(features)
        
        for i in range(num_nodes):
            G.add_node(i, features=features[i])
            
        for i in range(num_nodes):
            for j in range(num_nodes):
                if adj[i,j] > 0:
                    G.add_edge(i, j)
        
        pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=True, node_color='lightgreen')
        plt.title("Volleyball Action Graph")
        plt.show()