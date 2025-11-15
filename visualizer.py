"""
Visualization module for model analysis and comparison
"""
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import json
import os

class ModelVisualizer:
    def __init__(self, output_dir='static/plots'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
        
    def plot_metrics_comparison(self, evaluator):
        """Create comparison bar chart of all metrics - 4 separate graphs"""
        models = list(evaluator.results.keys())
        
        # Create 4 separate graphs for each metric
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('RMSE (Lower is Better)', 'MAE (Lower is Better)', 
                          'Correlation (Higher is Better)', 'Coverage (Higher is Better)'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        # RMSE
        rmse_values = [evaluator.results[model]['RMSE'] for model in models]
        fig.add_trace(
            go.Bar(x=models, y=rmse_values, name='RMSE', marker_color=colors[0], showlegend=False),
            row=1, col=1
        )
        
        # MAE
        mae_values = [evaluator.results[model]['MAE'] for model in models]
        fig.add_trace(
            go.Bar(x=models, y=mae_values, name='MAE', marker_color=colors[1], showlegend=False),
            row=1, col=2
        )
        
        # Correlation
        corr_values = [evaluator.results[model]['Correlation'] for model in models]
        fig.add_trace(
            go.Bar(x=models, y=corr_values, name='Correlation', marker_color=colors[2], showlegend=False),
            row=2, col=1
        )
        
        # Coverage
        coverage_values = [evaluator.results[model]['Coverage'] for model in models]
        fig.add_trace(
            go.Bar(x=models, y=coverage_values, name='Coverage', marker_color=colors[3], showlegend=False),
            row=2, col=2
        )
        
        # Update axes labels
        fig.update_xaxes(title_text="Models", row=2, col=1)
        fig.update_xaxes(title_text="Models", row=2, col=2)
        fig.update_yaxes(title_text="RMSE", row=1, col=1)
        fig.update_yaxes(title_text="MAE", row=1, col=2)
        fig.update_yaxes(title_text="Correlation", row=2, col=1)
        fig.update_yaxes(title_text="Coverage (%)", row=2, col=2)
        
        fig.update_layout(
            title_text="Model Performance Comparison - 4 Accuracy Metrics",
            height=800
        )
        
        filename = 'metrics_comparison.html'
        filepath = os.path.join(self.output_dir, filename)
        fig.write_html(filepath)
        return filename
    
    def plot_prediction_distribution(self, evaluator):
        """Plot distribution of predictions vs actual ratings"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f'{model} Predictions' for model in evaluator.results.keys()],
            specs=[[{"type": "scatter"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        row, col = 1, 1
        for model_name, results in evaluator.results.items():
            actual = results['Actual']
            predictions = results['Predictions']
            
            # Filter valid predictions
            valid_mask = (predictions > 0) & (predictions <= 5)
            actual_valid = actual[valid_mask]
            pred_valid = predictions[valid_mask]
            
            # Check if we have valid data
            if len(actual_valid) == 0 or len(pred_valid) == 0:
                # Add empty trace with message
                fig.add_trace(
                    go.Scatter(
                        x=[],
                        y=[],
                        mode='markers',
                        name=f'{model_name} (No valid predictions)',
                        marker=dict(size=3, opacity=0.5)
                    ),
                    row=row, col=col
                )
                col += 1
                if col > 2:
                    col = 1
                    row += 1
                continue
            
            fig.add_trace(
                go.Scatter(
                    x=actual_valid,
                    y=pred_valid,
                    mode='markers',
                    name=model_name,
                    marker=dict(size=3, opacity=0.5)
                ),
                row=row, col=col
            )
            
            # Add diagonal line
            min_val = min(min(actual_valid), min(pred_valid))
            max_val = max(max(actual_valid), max(pred_valid))
            fig.add_trace(
                go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    name='Perfect Prediction',
                    line=dict(dash='dash', color='red'),
                    showlegend=(row==1 and col==1)
                ),
                row=row, col=col
            )
            
            col += 1
            if col > 2:
                col = 1
                row += 1
        
        fig.update_xaxes(title_text="Actual Rating", row=2, col=1)
        fig.update_yaxes(title_text="Predicted Rating", row=2, col=1)
        fig.update_layout(
            title_text="Prediction vs Actual Ratings",
            height=800
        )
        
        filename = 'prediction_distribution.html'
        filepath = os.path.join(self.output_dir, filename)
        fig.write_html(filepath)
        return filename
    
    def plot_error_distribution(self, evaluator):
        """Plot error distribution for each model"""
        fig = go.Figure()
        
        for model_name, results in evaluator.results.items():
            actual = results['Actual']
            predictions = results['Predictions']
            
            valid_mask = (predictions > 0) & (predictions <= 5)
            errors = actual[valid_mask] - predictions[valid_mask]
            
            fig.add_trace(go.Histogram(
                x=errors,
                name=model_name,
                opacity=0.7,
                nbinsx=30
            ))
        
        fig.update_layout(
            title="Error Distribution (Actual - Predicted)",
            xaxis_title="Error",
            yaxis_title="Frequency",
            barmode='overlay',
            height=500
        )
        
        filename = 'error_distribution.html'
        filepath = os.path.join(self.output_dir, filename)
        fig.write_html(filepath)
        return filename
    
    def plot_coverage_comparison(self, evaluator):
        """Plot coverage comparison"""
        models = list(evaluator.results.keys())
        coverages = [evaluator.results[model]['Coverage'] for model in models]
        
        fig = go.Figure(data=[
            go.Bar(x=models, y=coverages, marker_color='lightblue')
        ])
        
        fig.update_layout(
            title="Model Coverage Comparison",
            xaxis_title="Model",
            yaxis_title="Coverage (%)",
            height=400
        )
        
        filename = 'coverage_comparison.html'
        filepath = os.path.join(self.output_dir, filename)
        fig.write_html(filepath)
        return filename
    
    def plot_radar_chart(self, evaluator):
        """Create radar chart comparing all models"""
        models = list(evaluator.results.keys())
        
        # Normalize metrics for radar chart (0-1 scale)
        max_rmse = max([evaluator.results[m]['RMSE'] for m in models])
        max_mae = max([evaluator.results[m]['MAE'] for m in models])
        max_corr = 1.0  # Correlation is already 0-1
        
        fig = go.Figure()
        
        for model_name in models:
            results = evaluator.results[model_name]
            # Invert RMSE and MAE (lower is better) and normalize
            rmse_norm = 1 - (results['RMSE'] / max_rmse)
            mae_norm = 1 - (results['MAE'] / max_mae)
            corr_norm = results['Correlation']
            coverage_norm = results['Coverage'] / 100
            
            fig.add_trace(go.Scatterpolar(
                r=[rmse_norm, mae_norm, corr_norm, coverage_norm],
                theta=['RMSE (inverted)', 'MAE (inverted)', 'Correlation', 'Coverage'],
                fill='toself',
                name=model_name
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Model Performance Radar Chart",
            height=600
        )
        
        filename = 'radar_chart.html'
        filepath = os.path.join(self.output_dir, filename)
        fig.write_html(filepath)
        return filename
    
    def plot_model_comparison_points(self, evaluator):
        """Create comparison chart with two key points for each model"""
        models = list(evaluator.results.keys())
        
        # Extract key metrics for each model
        metrics_data = {
            'RMSE': [evaluator.results[model]['RMSE'] for model in models],
            'MAE': [evaluator.results[model]['MAE'] for model in models],
            'Correlation': [evaluator.results[model]['Correlation'] for model in models],
            'Coverage': [evaluator.results[model]['Coverage'] for model in models]
        }
        
        fig = go.Figure()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        for i, model in enumerate(models):
            # First point: RMSE vs MAE (accuracy metrics)
            fig.add_trace(go.Scatter(
                x=[metrics_data['RMSE'][i]],
                y=[metrics_data['MAE'][i]],
                mode='markers+text',
                name=f'{model} - Accuracy',
                marker=dict(size=15, color=colors[i % len(colors)], symbol='circle'),
                text=[model],
                textposition='top center',
                showlegend=True
            ))
            
            # Second point: Correlation vs Coverage (reliability metrics)
            fig.add_trace(go.Scatter(
                x=[metrics_data['Correlation'][i]],
                y=[metrics_data['Coverage'][i]],
                mode='markers+text',
                name=f'{model} - Reliability',
                marker=dict(size=15, color=colors[i % len(colors)], symbol='square'),
                text=[f'{model}*'],
                textposition='top center',
                showlegend=True
            ))
        
        fig.update_layout(
            title="Model Comparison - Two Key Points Per Model",
            xaxis_title="RMSE / Correlation",
            yaxis_title="MAE / Coverage (%)",
            height=600,
            hovermode='closest'
        )
        
        filename = 'model_comparison_points.html'
        filepath = os.path.join(self.output_dir, filename)
        fig.write_html(filepath)
        return filename
    
    def create_all_plots(self, evaluator):
        """Create all visualization plots"""
        plots = {
            'metrics_comparison': self.plot_metrics_comparison(evaluator),
            'prediction_distribution': self.plot_prediction_distribution(evaluator),
            'error_distribution': self.plot_error_distribution(evaluator),
            'coverage_comparison': self.plot_coverage_comparison(evaluator),
            'radar_chart': self.plot_radar_chart(evaluator),
            'model_comparison_points': self.plot_model_comparison_points(evaluator)
        }
        return plots

