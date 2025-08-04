import torch
import torch.nn as nn
import numpy as np

class TotalLoss(nn.Module):
    def __init__(self, lambda_causal=0.01):
        """
        Combined loss function, including three types of loss:
        1. Cross-entropy loss for score prediction
        2. Negative log-likelihood loss for action prediction
        3. Causal regularisation loss
        
        Parameters:
            lambda_causal: Weight coefficient for the causal regularisation term
        """
        super(TotalLoss, self).__init__()
        self.criterion_score = nn.CrossEntropyLoss()
        self.criterion_action = nn.NLLLoss()
        self.lambda_causal = lambda_causal

    def forward(self, model, batch, dag_adj_matrix, original_feature_indices):
        """
        Compute the total loss
        
        Parameters:
            model: Prediction model
            batch: Batch containing input data and labels
            dag_adj_matrix: Adjacency matrix of the causal graph
            original_feature_indices: List of indices for the original features
            
        Returns:
            total_loss: Total loss value
            loss_score: Score prediction loss
            loss_action: Action prediction loss
            causal_loss: Causal regularisation loss
        """
        # Forward propagation to obtain prediction results
        score_pred, action_pred = model(batch["x"], batch["adj"])
        
        # Calculate score prediction loss
        loss_score = self.criterion_score(score_pred.squeeze(), batch["y_score"].squeeze().long())
        
        # Calculate action prediction loss
        loss_action = self.criterion_action(
            action_pred.view(-1, action_pred.size(-1)), 
            batch["y_action"].view(-1)
        )
        
        # Calculate causal regularisation loss
        weights = model.gcn1_action.get_weights()[:, original_feature_indices]
        expanded_dag_adj_matrix = np.repeat(
            dag_adj_matrix[np.newaxis, :, :], 
            weights.shape[0], 
            axis=0
        )
        causal_penalty = np.sum(
            np.abs(weights[:, :, np.newaxis]) * (1 - expanded_dag_adj_matrix)
        )
        causal_loss = self.lambda_causal * torch.tensor(
            causal_penalty, 
            requires_grad=True, 
            device=batch["x"].device
        )
        
        # Total loss
        total_loss = loss_score + loss_action + causal_loss
        
        return total_loss, loss_score, loss_action, causal_loss


def get_causal_regularization(model, weights, dag_adj_matrix):
    """
    Compute the causal regularisation term
    
    Parameters:
        model: Prediction model
        weights: Model weights
        dag_adj_matrix: Adjacency matrix of the causal graph
        
    Returns:
        causal_penalty: Value of the causal regularisation term
    """
    reg_loss = 0
    for w in weights:
        if len(w.shape) == 3:  # 3D weight matrix
            reg_loss += torch.sum(torch.abs(w) * (1 - dag_adj_matrix))
    return reg_loss