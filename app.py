"""
Flask application for Movie Recommendation System
"""
from flask import Flask, render_template, request, jsonify
import os
import sys
import pickle
import pandas as pd
from data_loader import DataLoader
from models import SVDModel, SVDPlusPlusModel, NMFModel, GNNRecommender
from evaluator import ModelEvaluator
from visualizer import ModelVisualizer
import numpy as np

app = Flask(__name__, static_folder='static', static_url_path='/static')
app.config['SECRET_KEY'] = 'movie-recommendation-system-2024'

# Global variables
data_loader = None
models = {}
evaluator = None
best_model_name = None
best_model = None
visualizer = None

def load_or_train_models():
    """Load pre-trained models or train new ones"""
    global data_loader, models, evaluator, best_model_name, best_model, visualizer
    
    print("Initializing data loader...")
    data_loader = DataLoader(data_path='data')
    data_loader.load_data(tmdb_file='TMDB_movie_dataset_v11.csv')
    
    # Check if models are already trained
    models_dir = 'saved_models'
    os.makedirs(models_dir, exist_ok=True)
    
    # Check for individual model files
    svd_file = os.path.join(models_dir, 'SVD.pkl')
    svdpp_file = os.path.join(models_dir, 'SVD++.pkl')
    nmf_file = os.path.join(models_dir, 'NMF.pkl')
    gnn_file = os.path.join(models_dir, 'GNN.pkl')
    evaluator_file = os.path.join(models_dir, 'evaluator.pkl')
    best_model_file = os.path.join(models_dir, 'best_model.pkl')
    best_model_info_file = os.path.join(models_dir, 'best_model_info.txt')
    
    if all(os.path.exists(f) for f in [svd_file, svdpp_file, nmf_file, gnn_file, evaluator_file, best_model_file]):
        print("Loading pre-trained models...")
        try:
            with open(svd_file, 'rb') as f:
                models['SVD'] = pickle.load(f)
            print("  ✓ Loaded SVD model")
            
            with open(svdpp_file, 'rb') as f:
                models['SVD++'] = pickle.load(f)
            print("  ✓ Loaded SVD++ model")
            
            with open(nmf_file, 'rb') as f:
                models['NMF'] = pickle.load(f)
            print("  ✓ Loaded NMF model")
            
            # GNN model loading with special handling for PyTorch
            try:
                import torch
                from models import GNNRecommender, GNNModel
                
                # Try loading with torch.save format first
                try:
                    gnn_state = torch.load(gnn_file, map_location='cpu')
                    # Reconstruct the GNNRecommender
                    gnn_model = GNNRecommender(
                        gnn_state['num_users'],
                        gnn_state['num_movies'],
                        embedding_dim=32,
                        hidden_dim=64
                    )
                    gnn_model.model.load_state_dict(gnn_state['model_state_dict'])
                    gnn_model.user_to_idx = gnn_state['user_to_idx']
                    gnn_model.movie_to_idx = gnn_state['movie_to_idx']
                    gnn_model.idx_to_movie = gnn_state['idx_to_movie']
                    if gnn_state['edge_index'] is not None:
                        gnn_model.edge_index = gnn_state['edge_index'].to(gnn_model.device)
                    if gnn_state['edge_weight'] is not None:
                        gnn_model.edge_weight = gnn_state['edge_weight'].to(gnn_model.device)
                    models['GNN'] = gnn_model
                    print("  ✓ Loaded GNN model (torch format)")
                except:
                    # Fallback to pickle loading
                    with open(gnn_file, 'rb') as f:
                        models['GNN'] = pickle.load(f)
                    print("  ✓ Loaded GNN model (pickle format)")
            except (AttributeError, RuntimeError, ImportError, TypeError, pickle.UnpicklingError, KeyError) as e:
                print(f"  ✗ Failed to load GNN model: {e}")
                print("  → GNN model will be retrained")
                models['GNN'] = None
            
            with open(evaluator_file, 'rb') as f:
                evaluator = pickle.load(f)
            print("  ✓ Loaded evaluator")
            
            with open(best_model_file, 'rb') as f:
                best_model = pickle.load(f)
            print("  ✓ Loaded best model")
            
            if os.path.exists(best_model_info_file):
                with open(best_model_info_file, 'r') as f:
                    best_model_name = f.read().strip()
            else:
                if evaluator.results and len(evaluator.results) > 0:
                    best_model_name = min(evaluator.results.items(), key=lambda x: x[1]['RMSE'])[0]
                else:
                    best_model_name = None
            
            # Check if any model failed to load
            if models.get('GNN') is None:
                print("\n⚠ Some models failed to load. Retraining all models...")
                # Delete corrupted model files
                for model_file in [svd_file, svdpp_file, nmf_file, gnn_file, evaluator_file, best_model_file, best_model_info_file]:
                    if os.path.exists(model_file):
                        try:
                            os.remove(model_file)
                        except:
                            pass
                train_models()
            else:
                print(f"\n✓ Loaded all models. Best model: {best_model_name}")
                
        except Exception as e:
            print(f"\n⚠ Error loading models: {e}")
            print("Retraining all models...")
            # Delete all model files
            for model_file in [svd_file, svdpp_file, nmf_file, gnn_file, evaluator_file, best_model_file, best_model_info_file]:
                if os.path.exists(model_file):
                    try:
                        os.remove(model_file)
                    except:
                        pass
            train_models()
    else:
        print("Training models...")
        train_models()
    
    visualizer = ModelVisualizer()
    
def train_models():
    """Train all models"""
    global data_loader, models, evaluator, best_model_name, best_model
    
    # Split data
    train_df, test_df = data_loader.get_train_test_split(test_size=0.2)
    
    evaluator = ModelEvaluator()
    
    # Train SVD
    print("\n=== Training SVD Model ===")
    svd_model = SVDModel(n_components=50)
    svd_model.fit(data_loader.user_item_matrix)
    models['SVD'] = svd_model
    svd_results = evaluator.evaluate_model(svd_model, 'SVD', test_df, data_loader)
    print(f"SVD - RMSE: {svd_results['RMSE']:.4f}, MAE: {svd_results['MAE']:.4f}")
    
    # Train SVD++
    print("\n=== Training SVD++ Model ===")
    svdpp_model = SVDPlusPlusModel(n_factors=50, n_epochs=20)
    svdpp_model.fit(train_df)
    models['SVD++'] = svdpp_model
    svdpp_results = evaluator.evaluate_model(svdpp_model, 'SVD++', test_df, data_loader)
    print(f"SVD++ - RMSE: {svdpp_results['RMSE']:.4f}, MAE: {svdpp_results['MAE']:.4f}")
    
    # Train NMF
    print("\n=== Training NMF Model ===")
    nmf_model = NMFModel(n_components=50)
    nmf_model.fit(data_loader.user_item_matrix)
    models['NMF'] = nmf_model
    nmf_results = evaluator.evaluate_model(nmf_model, 'NMF', test_df, data_loader)
    print(f"NMF - RMSE: {nmf_results['RMSE']:.4f}, MAE: {nmf_results['MAE']:.4f}")
    
    # Train GNN
    print("\n=== Training GNN Model ===")
    num_users = len(data_loader.user_to_idx)
    num_movies = len(data_loader.movie_to_idx)
    gnn_model = GNNRecommender(num_users, num_movies, embedding_dim=32, hidden_dim=64)
    gnn_model.fit(train_df, epochs=30, lr=0.01)
    models['GNN'] = gnn_model
    gnn_results = evaluator.evaluate_model(gnn_model, 'GNN', test_df, data_loader)
    print(f"GNN - RMSE: {gnn_results['RMSE']:.4f}, MAE: {gnn_results['MAE']:.4f}")
    
    # Determine best model
    if not evaluator.results or len(evaluator.results) == 0:
        raise ValueError("No model evaluation results available")
    
    best_model_name = min(evaluator.results.items(), key=lambda x: x[1]['RMSE'])[0]
    best_model = models[best_model_name]
    print(f"\n=== Best Model: {best_model_name} ===")
    print(f"Best Model RMSE: {evaluator.results[best_model_name]['RMSE']:.4f}")
    print(f"Best Model MAE: {evaluator.results[best_model_name]['MAE']:.4f}")
    
    # Save models separately
    models_dir = 'saved_models'
    os.makedirs(models_dir, exist_ok=True)
    
    print("\nSaving models...")
    with open(os.path.join(models_dir, 'SVD.pkl'), 'wb') as f:
        pickle.dump(models['SVD'], f)
    print("  ✓ Saved SVD model")
    
    with open(os.path.join(models_dir, 'SVD++.pkl'), 'wb') as f:
        pickle.dump(models['SVD++'], f)
    print("  ✓ Saved SVD++ model")
    
    with open(os.path.join(models_dir, 'NMF.pkl'), 'wb') as f:
        pickle.dump(models['NMF'], f)
    print("  ✓ Saved NMF model")
    
    # Save GNN model with PyTorch's native save (more reliable than pickle)
    try:
        import torch
        gnn_path = os.path.join(models_dir, 'GNN.pkl')
        # Save model state and other necessary attributes
        gnn_state = {
            'model_state_dict': models['GNN'].model.state_dict(),
            'num_users': models['GNN'].num_users,
            'num_movies': models['GNN'].num_movies,
            'user_to_idx': models['GNN'].user_to_idx,
            'movie_to_idx': models['GNN'].movie_to_idx,
            'idx_to_movie': models['GNN'].idx_to_movie,
            'edge_index': models['GNN'].edge_index.cpu() if hasattr(models['GNN'], 'edge_index') else None,
            'edge_weight': models['GNN'].edge_weight.cpu() if hasattr(models['GNN'], 'edge_weight') else None,
        }
        torch.save(gnn_state, gnn_path)
        print("  ✓ Saved GNN model")
    except Exception as e:
        print(f"  ⚠ Warning: Could not save GNN model: {e}")
        print("  → GNN model will be retrained on next run")
    
    with open(os.path.join(models_dir, 'evaluator.pkl'), 'wb') as f:
        pickle.dump(evaluator, f)
    print("  ✓ Saved evaluator")
    
    # Save best model separately
    with open(os.path.join(models_dir, 'best_model.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
    with open(os.path.join(models_dir, 'best_model_info.txt'), 'w') as f:
        f.write(best_model_name)
    print(f"  ✓ Saved best model ({best_model_name})")
    
    print("\nAll models saved successfully!")

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    """Analysis page with model comparisons"""
    global evaluator, visualizer, best_model_name
    
    if evaluator is None or visualizer is None:
        return "Models not loaded. Please wait for training to complete.", 500
    
    # Check if evaluator has results
    if not evaluator.results or len(evaluator.results) == 0:
        return "No model evaluation results found. Please train models first.", 500
    
    # Create all visualizations
    plots = visualizer.create_all_plots(evaluator)
    
    # Get comparison summary
    comparison_df = evaluator.get_comparison_summary()
    comparison_html = comparison_df.to_html(classes='table table-striped', table_id='comparison-table', index=False)
    
    # Safely get best model name
    best_model_display = best_model_name if best_model_name else "Not determined"
    
    return render_template('analysis.html', 
                         plots=plots,
                         comparison_table=comparison_html,
                         best_model=best_model_display)

@app.route('/recommendations')
def recommendations():
    """Recommendations page"""
    global best_model_name
    
    return render_template('recommendations.html', 
                         best_model=best_model_name)

@app.route('/api/search_movie', methods=['POST'])
def search_movie():
    """API endpoint to search for movies by name - optimized"""
    global data_loader
    
    try:
        data = request.json
        search_query = data.get('query', '').strip().lower()
        
        if not search_query or len(search_query) < 2:
            return jsonify({'movies': []})
        
        # Search movies by title (optimized - limit search space)
        movies_df = data_loader.movies_df
        if movies_df is None:
            return jsonify({'movies': []})
        
        # Optimized search - limit to first 5000 movies for speed
        search_df = movies_df.head(5000) if len(movies_df) > 5000 else movies_df
        
        # Filter movies that contain the search query
        mask = search_df['title'].str.lower().str.contains(search_query, na=False)
        matching_movies = search_df[mask].head(10)
        
        # Fast results without calling get_movie_info for each
        results = []
        for _, row in matching_movies.iterrows():
            # Extract genres quickly
            genres_str = 'Unknown'
            try:
                genres_data = row.get('genres', '')
                if pd.notna(genres_data) and genres_data:
                    if isinstance(genres_data, str) and genres_data.startswith('['):
                        import ast
                        genres_list = ast.literal_eval(genres_data)
                        genre_names = []
                        for g in genres_list:
                            if isinstance(g, dict) and 'name' in g:
                                genre_names.append(g['name'])
                            elif isinstance(g, str):
                                genre_names.append(g)
                        genres_str = '|'.join(genre_names) if genre_names else 'Unknown'
                    else:
                        genres_str = str(genres_data)
            except:
                pass
            
            results.append({
                'movieId': int(row['id']),
                'title': str(row.get('title', 'Unknown')),
                'genres': genres_str
            })
        
        return jsonify({'movies': results})
    
    except Exception as e:
        return jsonify({'error': str(e), 'movies': []}), 500

@app.route('/api/recommend', methods=['POST'])
def get_recommendations():
    """API endpoint to get recommendations based on a movie"""
    global data_loader, best_model, best_model_name
    
    try:
        data = request.json
        movie_id = int(data.get('movie_id'))
        n_recommendations = 10  # Fixed to 10 as requested
        
        # Get the movie information
        movie_info = data_loader.get_movie_info(movie_id)
        if not movie_info or movie_info.get('title') == f'Movie {movie_id}':
            return jsonify({'error': 'Movie not found'}), 404
        
        # Find users who liked this movie (rated it highly)
        movie_ratings = data_loader.ratings_df[data_loader.ratings_df['movieId'] == movie_id]
        
        # If no ratings found, use optimized genre-based and similarity-based recommendations
        if len(movie_ratings) == 0:
            # Get movie genres (optimized - parse once)
            movie_genres = set(movie_info.get('genres', '').split('|')) if movie_info.get('genres') else set()
            movie_genres.discard('')  # Remove empty strings
            
            # Pre-compute movie ratings averages (much faster)
            movie_avg_ratings = data_loader.ratings_df.groupby('movieId')['rating'].mean().to_dict()
            
            # Limit search to movies with ratings or high popularity (much faster)
            # Get top 1000 most popular movies or movies with ratings
            if 'popularity' in data_loader.movies_df.columns:
                candidate_movies = data_loader.movies_df.nlargest(1000, 'popularity')
            else:
                # If no popularity, use movies with ratings
                rated_movie_ids = set(data_loader.ratings_df['movieId'].unique())
                candidate_movies = data_loader.movies_df[data_loader.movies_df['id'].isin(rated_movie_ids)].head(1000)
            
            # Fast genre matching using vectorized operations
            similar_movies = []
            for _, row in candidate_movies.iterrows():
                if row['id'] == movie_id:
                    continue
                
                # Fast genre extraction from row
                try:
                    import ast
                    genres_str = row.get('genres', '')
                    if pd.notna(genres_str) and genres_str:
                        if isinstance(genres_str, str) and genres_str.startswith('['):
                            genres_list = ast.literal_eval(genres_str)
                            other_genres = set()
                            for g in genres_list:
                                if isinstance(g, dict) and 'name' in g:
                                    other_genres.add(g['name'])
                                elif isinstance(g, str):
                                    other_genres.add(g)
                        else:
                            other_genres = set(str(genres_str).split('|'))
                        other_genres.discard('')
                    else:
                        other_genres = set()
                except:
                    other_genres = set()
                
                # Count common genres
                if movie_genres and other_genres:
                    common_genres = len(movie_genres & other_genres)
                    if common_genres > 0:
                        movie_id_other = row['id']
                        avg_rating = movie_avg_ratings.get(movie_id_other, 4.0)
                        similar_movies.append({
                            'movieId': movie_id_other,
                            'score': common_genres * avg_rating,
                            'avg_rating': avg_rating
                        })
            
            # Sort by score and get top recommendations
            similar_movies.sort(key=lambda x: x['score'], reverse=True)
            top_movies = [m['movieId'] for m in similar_movies[:n_recommendations]]
            
            # If still not enough, add popular movies quickly
            if len(top_movies) < n_recommendations:
                if 'popularity' in data_loader.movies_df.columns:
                    popular_movies = data_loader.movies_df.nlargest(50, 'popularity')
                    for _, row in popular_movies.iterrows():
                        if row['id'] not in top_movies and row['id'] != movie_id:
                            top_movies.append(row['id'])
                            if len(top_movies) >= n_recommendations:
                                break
            
            # Get movie information (batch optimized)
            result = []
            for movie_id_rec in top_movies[:n_recommendations]:
                movie_info_rec = data_loader.get_movie_info(movie_id_rec)
                movie_rating = movie_avg_ratings.get(movie_id_rec, 4.0)
                result.append({
                    'movieId': movie_id_rec,
                    'title': movie_info_rec.get('title', f'Movie {movie_id_rec}'),
                    'genres': movie_info_rec.get('genres', 'Unknown'),
                    'predicted_rating': round(movie_rating, 2)
                })
            
            return jsonify({
                'recommendations': result,
                'model': 'Genre-based Similarity',
                'based_on': movie_info.get('title', 'Unknown')
            })
        
        # Get users who rated this movie 4.0 or higher
        high_raters = movie_ratings[movie_ratings['rating'] >= 4.0]['userId'].unique()
        
        if len(high_raters) == 0:
            # If no high raters, use all users who rated it
            high_raters = movie_ratings['userId'].unique()
        
        # Get movies liked by these users (excluding the input movie)
        user_movies = data_loader.ratings_df[
            (data_loader.ratings_df['userId'].isin(high_raters)) &
            (data_loader.ratings_df['movieId'] != movie_id) &
            (data_loader.ratings_df['rating'] >= 4.0)
        ]
        
        # Count how many users liked each movie
        movie_scores = user_movies.groupby('movieId').agg({
            'rating': ['mean', 'count']
        }).reset_index()
        movie_scores.columns = ['movieId', 'avg_rating', 'user_count']
        movie_scores['score'] = movie_scores['avg_rating'] * movie_scores['user_count']
        
        # Get top recommendations
        top_movies = movie_scores.nlargest(n_recommendations, 'score')['movieId'].tolist()
        
        # If we don't have enough, use the model to get more
        if len(top_movies) < n_recommendations:
            # Use a representative user (most active user who liked the movie)
            if len(high_raters) > 0:
                user_activity = data_loader.ratings_df[data_loader.ratings_df['userId'].isin(high_raters)].groupby('userId').size()
                best_user = user_activity.idxmax()
                
                # Get user's rated movies to exclude
                user_ratings = data_loader.ratings_df[data_loader.ratings_df['userId'] == best_user]
                exclude_items = set(user_ratings['movieId'].tolist())
                
                # Get model recommendations
                if best_model_name == 'SVD' or best_model_name == 'NMF':
                    user_idx = data_loader.user_to_idx.get(best_user)
                    if user_idx is not None:
                        model_recs = best_model.recommend(user_idx, n_recommendations, exclude_items)
                        model_movies = [data_loader.idx_to_movie[idx] for idx, _ in model_recs]
                        # Add to top_movies, avoiding duplicates
                        for mid in model_movies:
                            if mid not in top_movies and mid != movie_id:
                                top_movies.append(mid)
                                if len(top_movies) >= n_recommendations:
                                    break
        
        # Pre-compute movie ratings averages (optimization)
        movie_avg_ratings = data_loader.ratings_df.groupby('movieId')['rating'].mean().to_dict()
        
        # Get movie information (batch optimized)
        result = []
        for movie_id_rec in top_movies[:n_recommendations]:
            movie_info_rec = data_loader.get_movie_info(movie_id_rec)
            movie_rating = movie_avg_ratings.get(movie_id_rec, 4.0)
            result.append({
                'movieId': movie_id_rec,
                'title': movie_info_rec.get('title', f'Movie {movie_id_rec}'),
                'genres': movie_info_rec.get('genres', 'Unknown'),
                'predicted_rating': round(movie_rating, 2)
            })
        
        return jsonify({
            'recommendations': result,
            'model': best_model_name,
            'based_on': movie_info.get('title', 'Unknown')
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/user_ratings/<int:user_id>')
def get_user_ratings(user_id):
    """Get user's rating history"""
    global data_loader
    
    user_ratings = data_loader.ratings_df[data_loader.ratings_df['userId'] == user_id].head(20)
    
    result = []
    for _, row in user_ratings.iterrows():
        movie_info = data_loader.get_movie_info(row['movieId'])
        result.append({
            'movieId': row['movieId'],
            'title': movie_info.get('title', f'Movie {row["movieId"]}'),
            'genres': movie_info.get('genres', 'Unknown'),
            'rating': row['rating']
        })
    
    return jsonify({'ratings': result})

@app.route('/static/plots/<path:filename>')
def serve_plot(filename):
    """Serve plot files"""
    from flask import send_from_directory
    return send_from_directory('static/plots', filename)

if __name__ == '__main__':
    try:
        print("Starting Movie Recommendation System...")
        load_or_train_models()
        print("\n" + "="*50)
        print("Server starting...")
        print("Access the application at: http://localhost:5000")
        print("Press Ctrl+C to stop the server")
        print("="*50 + "\n")
        # Disable debug mode for better performance, use threaded for faster responses
        app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
    except ImportError as e:
        print("\n" + "="*50)
        print("ERROR: Missing required dependencies!")
        print("="*50)
        print(f"Error: {e}")
        print("\nPlease install dependencies by running:")
        print("  pip install -r requirements.txt")
        print("\nOr run the dependency checker:")
        print("  python check_dependencies.py")
        sys.exit(1)
    except Exception as e:
        print("\n" + "="*50)
        print("ERROR: An error occurred!")
        print("="*50)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

