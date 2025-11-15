"""
Implementation of 4 recommendation models:
1. Graph Neural Network (GNN)
2. SVD (Singular Value Decomposition)
3. SVD++ (Enhanced SVD)
4. Non-negative Matrix Factorization (NMF)
"""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF
from sklearn.decomposition import TruncatedSVD
# Removed surprise dependency - implementing SVD++ from scratch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import pandas as pd

class SVDModel:
    """SVD-based recommendation model"""
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.model = None
        self.user_factors = None
        self.item_factors = None
        self.user_mean = None
        
    def fit(self, user_item_matrix):
        """Train SVD model"""
        # Convert to dense matrix (centered)
        if isinstance(user_item_matrix, csr_matrix):
            matrix = user_item_matrix.toarray()
        else:
            matrix = user_item_matrix
            
        # Handle NaN values
        matrix = np.nan_to_num(matrix, nan=0.0)
        
        # Center by user mean
        self.user_mean = np.mean(matrix, axis=1, keepdims=True)
        matrix_centered = matrix - self.user_mean
        
        # Apply SVD
        self.model = TruncatedSVD(n_components=self.n_components, random_state=42)
        self.user_factors = self.model.fit_transform(matrix_centered)
        self.item_factors = self.model.components_.T
        
    def predict(self, user_idx, item_idx):
        """Predict rating for user-item pair"""
        if self.user_factors is None or self.item_factors is None:
            return 0.0
        pred = np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
        return pred + self.user_mean[user_idx, 0]
    
    def recommend(self, user_idx, n_recommendations=10, exclude_items=None):
        """Get top N recommendations for user"""
        if exclude_items is None:
            exclude_items = set()
            
        scores = np.dot(self.user_factors[user_idx], self.item_factors.T) + self.user_mean[user_idx, 0]
        
        # Exclude already rated items
        for item_idx in exclude_items:
            scores[item_idx] = -np.inf
            
        top_items = np.argsort(scores)[::-1][:n_recommendations]
        return [(idx, scores[idx]) for idx in top_items if scores[idx] > 0]


class SVDPlusPlusModel:
    """SVD++ model - Enhanced SVD with implicit feedback (implemented from scratch)"""
    def __init__(self, n_factors=50, n_epochs=20, lr=0.01, reg=0.02):
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr  # learning rate
        self.reg = reg  # regularization
        self.user_factors = None
        self.item_factors = None
        self.user_bias = None
        self.item_bias = None
        self.global_bias = None
        self.user_to_idx = {}
        self.item_to_idx = {}
        self.idx_to_item = {}
        self.user_items = {}  # For implicit feedback
        
    def fit(self, ratings_df):
        """Train SVD++ model"""
        # Create mappings
        unique_users = sorted(ratings_df['userId'].unique())
        unique_items = sorted(ratings_df['movieId'].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        n_users = len(unique_users)
        n_items = len(unique_items)
        
        # Initialize factors and biases
        np.random.seed(42)
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (n_items, self.n_factors))
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        self.global_bias = ratings_df['rating'].mean()
        
        # Build user-item sets for implicit feedback
        self.user_items = {}
        for user_id in unique_users:
            user_items = ratings_df[ratings_df['userId'] == user_id]['movieId'].values
            self.user_items[user_id] = set(user_items)
        
        # Training loop
        for epoch in range(self.n_epochs):
            total_error = 0
            count = 0
            
            for _, row in ratings_df.iterrows():
                user_id = row['userId']
                item_id = row['movieId']
                rating = row['rating']
                
                user_idx = self.user_to_idx[user_id]
                item_idx = self.item_to_idx[item_id]
                
                # Calculate implicit feedback term
                implicit_feedback = np.zeros(self.n_factors)
                if user_id in self.user_items and len(self.user_items[user_id]) > 0:
                    for rated_item_id in self.user_items[user_id]:
                        if rated_item_id in self.item_to_idx:
                            rated_item_idx = self.item_to_idx[rated_item_id]
                            implicit_feedback += self.item_factors[rated_item_idx]
                    implicit_feedback /= np.sqrt(len(self.user_items[user_id]))
                
                # Prediction
                pred = (self.global_bias + 
                       self.user_bias[user_idx] + 
                       self.item_bias[item_idx] +
                       np.dot(self.user_factors[user_idx] + implicit_feedback, 
                             self.item_factors[item_idx]))
                
                # Clip prediction to valid range
                pred = np.clip(pred, 1.0, 5.0)
                
                # Error
                error = rating - pred
                total_error += error ** 2
                count += 1
                
                # Update biases
                user_bias_update = error - self.reg * self.user_bias[user_idx]
                item_bias_update = error - self.reg * self.item_bias[item_idx]
                
                self.user_bias[user_idx] += self.lr * user_bias_update
                self.item_bias[item_idx] += self.lr * item_bias_update
                
                # Update factors
                user_factor_update = (error * self.item_factors[item_idx] - 
                                     self.reg * self.user_factors[user_idx])
                item_factor_update = (error * (self.user_factors[user_idx] + implicit_feedback) - 
                                     self.reg * self.item_factors[item_idx])
                
                self.user_factors[user_idx] += self.lr * user_factor_update
                self.item_factors[item_idx] += self.lr * item_factor_update
            
            if (epoch + 1) % 5 == 0:
                rmse = np.sqrt(total_error / count) if count > 0 else 0
                print(f"  Epoch {epoch+1}/{self.n_epochs}, RMSE: {rmse:.4f}")
        
    def predict(self, user_id, item_id):
        """Predict rating for user-item pair"""
        if self.user_factors is None:
            return 0.0
        
        if user_id not in self.user_to_idx or item_id not in self.item_to_idx:
            return self.global_bias
        
        user_idx = self.user_to_idx[user_id]
        item_idx = self.item_to_idx[item_id]
        
        # Calculate implicit feedback
        implicit_feedback = np.zeros(self.n_factors)
        if user_id in self.user_items and len(self.user_items[user_id]) > 0:
            for rated_item_id in self.user_items[user_id]:
                if rated_item_id in self.item_to_idx:
                    rated_item_idx = self.item_to_idx[rated_item_id]
                    implicit_feedback += self.item_factors[rated_item_idx]
            implicit_feedback /= np.sqrt(len(self.user_items[user_id]))
        
        # Prediction
        pred = (self.global_bias + 
               self.user_bias[user_idx] + 
               self.item_bias[item_idx] +
               np.dot(self.user_factors[user_idx] + implicit_feedback, 
                     self.item_factors[item_idx]))
        
        return np.clip(pred, 1.0, 5.0)
    
    def recommend(self, user_id, n_recommendations=10, exclude_items=None):
        """Get top N recommendations for user"""
        if user_id not in self.user_to_idx:
            return []
        
        if exclude_items is None:
            exclude_items = set()
        
        user_idx = self.user_to_idx[user_id]
        
        # Calculate implicit feedback
        implicit_feedback = np.zeros(self.n_factors)
        if user_id in self.user_items and len(self.user_items[user_id]) > 0:
            for rated_item_id in self.user_items[user_id]:
                if rated_item_id in self.item_to_idx:
                    rated_item_idx = self.item_to_idx[rated_item_id]
                    implicit_feedback += self.item_factors[rated_item_idx]
            implicit_feedback /= np.sqrt(len(self.user_items[user_id]))
        
        # Calculate scores for all items
        predictions = []
        for item_idx, item_id in self.idx_to_item.items():
            if item_id in exclude_items:
                continue
            
            pred = (self.global_bias + 
                   self.user_bias[user_idx] + 
                   self.item_bias[item_idx] +
                   np.dot(self.user_factors[user_idx] + implicit_feedback, 
                         self.item_factors[item_idx]))
            
            predictions.append((item_id, np.clip(pred, 1.0, 5.0)))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]


class NMFModel:
    """Non-negative Matrix Factorization model"""
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.model = None
        self.user_factors = None
        self.item_factors = None
        
    def fit(self, user_item_matrix):
        """Train NMF model"""
        # Convert to dense and handle zeros
        if isinstance(user_item_matrix, csr_matrix):
            matrix = user_item_matrix.toarray()
        else:
            matrix = user_item_matrix
            
        # Replace zeros with small positive value for NMF
        matrix = np.maximum(matrix, 0.1)
        
        self.model = NMF(n_components=self.n_components, random_state=42, max_iter=200)
        self.user_factors = self.model.fit_transform(matrix)
        self.item_factors = self.model.components_.T
        
    def predict(self, user_idx, item_idx):
        """Predict rating for user-item pair"""
        if self.user_factors is None or self.item_factors is None:
            return 0.0
        return np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
    
    def recommend(self, user_idx, n_recommendations=10, exclude_items=None):
        """Get top N recommendations for user"""
        if exclude_items is None:
            exclude_items = set()
            
        scores = np.dot(self.user_factors[user_idx], self.item_factors.T)
        
        # Exclude already rated items
        for item_idx in exclude_items:
            scores[item_idx] = -np.inf
            
        top_items = np.argsort(scores)[::-1][:n_recommendations]
        return [(idx, scores[idx]) for idx in top_items if scores[idx] > 0]


class GNNModel(nn.Module):
    """Graph Neural Network for recommendation"""
    def __init__(self, num_users, num_movies, embedding_dim=64, hidden_dim=128):
        super(GNNModel, self).__init__()
        self.num_users = num_users
        self.num_movies = num_movies
        self.embedding_dim = embedding_dim
        
        # User and movie embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.movie_embedding = nn.Embedding(num_movies, embedding_dim)
        
        # GNN layers
        self.conv1 = GCNConv(embedding_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        # Final prediction layer
        self.fc = nn.Linear(hidden_dim * 2, 1)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.movie_embedding.weight, std=0.1)
        
    def forward(self, user_idx, movie_idx, edge_index, edge_weight=None):
        # Get embeddings
        user_emb = self.user_embedding(user_idx)
        movie_emb = self.movie_embedding(movie_idx)
        
        # Combine for graph
        x = torch.cat([user_emb, movie_emb], dim=0)
        
        # Apply GNN layers
        x = F.relu(self.conv1(x, edge_index, edge_weight))
        x = F.dropout(x, training=self.training)
        x = self.conv2(x, edge_index, edge_weight)
        
        # Get user and movie representations
        user_repr = x[user_idx]
        movie_repr = x[movie_idx + self.num_users]
        
        # Concatenate and predict
        combined = torch.cat([user_repr, movie_repr], dim=1)
        rating = torch.sigmoid(self.fc(combined)) * 4 + 1  # Scale to 1-5
        
        return rating.squeeze()


class GNNRecommender:
    """Wrapper for GNN model training and recommendation"""
    def __init__(self, num_users, num_movies, embedding_dim=64, hidden_dim=128):
        self.num_users = num_users
        self.num_movies = num_movies
        self.model = GNNModel(num_users, num_movies, embedding_dim, hidden_dim)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.user_to_idx = {}
        self.movie_to_idx = {}
        self.idx_to_movie = {}
        
    def _build_graph(self, ratings_df):
        """Build graph from ratings data"""
        # Create mappings
        unique_users = sorted(ratings_df['userId'].unique())
        unique_movies = sorted(ratings_df['movieId'].unique())
        
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.movie_to_idx = {movie: idx for idx, movie in enumerate(unique_movies)}
        self.idx_to_movie = {idx: movie for movie, idx in self.movie_to_idx.items()}
        
        # Create edges (user-movie interactions)
        user_nodes = [self.user_to_idx[u] for u in ratings_df['userId']]
        movie_nodes = [self.movie_to_idx[m] + self.num_users for m in ratings_df['movieId']]
        
        # Bidirectional edges
        edge_index = torch.tensor([
            user_nodes + movie_nodes,
            movie_nodes + user_nodes
        ], dtype=torch.long)
        
        # Edge weights (ratings normalized)
        ratings_normalized = (ratings_df['rating'].values - 1) / 4.0
        edge_weight = torch.tensor(list(ratings_normalized) * 2, dtype=torch.float)
        
        return edge_index, edge_weight
    
    def fit(self, ratings_df, epochs=50, lr=0.01):
        """Train GNN model"""
        edge_index, edge_weight = self._build_graph(ratings_df)
        edge_index = edge_index.to(self.device)
        edge_weight = edge_weight.to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        
        # Sample training pairs
        user_indices = torch.tensor([self.user_to_idx[u] for u in ratings_df['userId']], dtype=torch.long).to(self.device)
        movie_indices = torch.tensor([self.movie_to_idx[m] for m in ratings_df['movieId']], dtype=torch.long).to(self.device)
        true_ratings = torch.tensor(ratings_df['rating'].values, dtype=torch.float).to(self.device)
        
        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            pred_ratings = self.model(user_indices, movie_indices, edge_index, edge_weight)
            loss = criterion(pred_ratings, true_ratings)
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
        
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        
    def predict(self, user_id, movie_id):
        """Predict rating for user-item pair"""
        if user_id not in self.user_to_idx or movie_id not in self.movie_to_idx:
            return 0.0
            
        self.model.eval()
        with torch.no_grad():
            user_idx = torch.tensor([self.user_to_idx[user_id]], dtype=torch.long).to(self.device)
            movie_idx = torch.tensor([self.movie_to_idx[movie_id]], dtype=torch.long).to(self.device)
            pred = self.model(user_idx, movie_idx, self.edge_index, self.edge_weight)
            return pred.cpu().item()
    
    def recommend(self, user_id, n_recommendations=10, exclude_items=None):
        """Get top N recommendations for user"""
        if user_id not in self.user_to_idx:
            return []
            
        if exclude_items is None:
            exclude_items = set()
        
        self.model.eval()
        user_idx = torch.tensor([self.user_to_idx[user_id]], dtype=torch.long).to(self.device)
        
        predictions = []
        with torch.no_grad():
            for movie_id, movie_idx in self.movie_to_idx.items():
                if movie_id in exclude_items:
                    continue
                movie_idx_tensor = torch.tensor([movie_idx], dtype=torch.long).to(self.device)
                pred = self.model(user_idx, movie_idx_tensor, self.edge_index, self.edge_weight)
                predictions.append((movie_id, pred.cpu().item()))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n_recommendations]

