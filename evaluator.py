"""
Model evaluation and comparison module
"""
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
import pandas as pd

class ModelEvaluator:
    def __init__(self):
        self.results = {}
        
    def evaluate_model(self, model, model_name, test_data, data_loader):
        """Evaluate a model on test data"""
        predictions = []
        actual_ratings = []
        
        print(f"Evaluating {model_name}...")
        
        for idx, row in test_data.iterrows():
            user_id = row['userId']
            movie_id = row['movieId']
            actual_rating = row['rating']
            
            try:
                if model_name == 'SVD++':
                    pred_rating = model.predict(user_id, movie_id)
                elif model_name == 'GNN':
                    pred_rating = model.predict(user_id, movie_id)
                else:
                    # SVD and NMF use indices
                    user_idx = data_loader.user_to_idx.get(user_id)
                    movie_idx = data_loader.movie_to_idx.get(movie_id)
                    if user_idx is not None and movie_idx is not None:
                        pred_rating = model.predict(user_idx, movie_idx)
                    else:
                        pred_rating = 0.0
                
                predictions.append(pred_rating)
                actual_ratings.append(actual_rating)
            except:
                predictions.append(0.0)
                actual_ratings.append(actual_rating)
        
        # Calculate metrics
        predictions = np.array(predictions)
        actual_ratings = np.array(actual_ratings)
        
        # Filter out invalid predictions
        valid_mask = (predictions > 0) & (predictions <= 5)
        if valid_mask.sum() > 0:
            predictions_valid = predictions[valid_mask]
            actual_valid = actual_ratings[valid_mask]
        else:
            predictions_valid = predictions
            actual_valid = actual_ratings
        
        mse = mean_squared_error(actual_valid, predictions_valid)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(actual_valid, predictions_valid)
        
        # Calculate correlation
        if len(predictions_valid) > 1:
            try:
                correlation, _ = pearsonr(actual_valid, predictions_valid)
            except:
                correlation = 0.0
        else:
            correlation = 0.0
        
        # Calculate coverage (percentage of test items that can be predicted)
        coverage = valid_mask.sum() / len(actual_ratings) * 100
        
        results = {
            'RMSE': rmse,
            'MAE': mae,
            'MSE': mse,
            'Correlation': correlation,
            'Coverage': coverage,
            'Predictions': predictions,
            'Actual': actual_ratings
        }
        
        self.results[model_name] = results
        return results
    
    def get_comparison_summary(self):
        """Get summary comparison of all models"""
        summary = []
        for model_name, results in self.results.items():
            summary.append({
                'Model': model_name,
                'RMSE': f"{results['RMSE']:.4f}",
                'MAE': f"{results['MAE']:.4f}",
                'Correlation': f"{results['Correlation']:.4f}",
                'Coverage': f"{results['Coverage']:.2f}%"
            })
        return pd.DataFrame(summary)
    
    def get_best_model(self):
        """Get the best model based on RMSE"""
        if not self.results:
            return None
        
        best_model = min(self.results.items(), key=lambda x: x[1]['RMSE'])
        return best_model[0], best_model[1]

