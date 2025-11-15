"""
Data loading and preprocessing module for TMDB Movies Dataset
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import ast

class DataLoader:
    def __init__(self, data_path='data'):
        self.data_path = data_path
        self.ratings_df = None
        self.movies_df = None
        self.user_item_matrix = None
        
    def load_data(self, tmdb_file='TMDB_movie_dataset_v11.csv'):
        """Load TMDB dataset and create user-movie interactions"""
        tmdb_path = os.path.join(self.data_path, tmdb_file)
        
        print("Loading TMDB dataset...")
        
        if not os.path.exists(tmdb_path):
            raise FileNotFoundError(f"Dataset file not found: {tmdb_path}")
        
        # Load TMDB dataset
        self.movies_df = pd.read_csv(tmdb_path)
        print(f"Loaded {len(self.movies_df)} movies from TMDB dataset")
        
        # Create user-movie interactions based on different features
        self._create_ratings_from_features()
        
        # Preprocess data
        self._preprocess()
        
    def _create_ratings_from_features(self):
        """Create user-movie ratings based on different columns/features"""
        print("Creating user-movie interactions from dataset features...")
        
        # Clean and prepare data
        self.movies_df = self.movies_df.dropna(subset=['vote_average', 'vote_count', 'genres'])
        self.movies_df = self.movies_df[self.movies_df['vote_count'] > 0]
        
        # Create synthetic users based on different preferences
        # Each "user" represents a different preference profile
        np.random.seed(42)
        
        ratings_list = []
        
        # Method 1: Users based on genre preferences
        if 'genres' in self.movies_df.columns:
            # Extract unique genres
            all_genres = set()
            for genres_str in self.movies_df['genres'].dropna():
                try:
                    if isinstance(genres_str, str):
                        genres_list = ast.literal_eval(genres_str) if genres_str.startswith('[') else [genres_str]
                        if isinstance(genres_list, list):
                            for g in genres_list:
                                if isinstance(g, dict) and 'name' in g:
                                    all_genres.add(g['name'])
                                elif isinstance(g, str):
                                    all_genres.add(g)
                except:
                    pass
            
            # Create users for each genre
            genre_users = {genre: idx + 1 for idx, genre in enumerate(sorted(all_genres))}
            
            for idx, row in self.movies_df.iterrows():
                movie_id = row['id']
                vote_avg = row['vote_average']
                vote_count = row['vote_count']
                
                # Skip if invalid
                if pd.isna(vote_avg) or vote_avg <= 0:
                    continue
                
                # Get genres for this movie
                try:
                    genres_str = row['genres']
                    if isinstance(genres_str, str):
                        genres_list = ast.literal_eval(genres_str) if genres_str.startswith('[') else [genres_str]
                        if isinstance(genres_list, list):
                            for g in genres_list:
                                genre_name = g['name'] if isinstance(g, dict) and 'name' in g else str(g)
                                if genre_name in genre_users:
                                    user_id = genre_users[genre_name]
                                    # Create rating based on vote_average with some variation
                                    base_rating = min(5.0, max(1.0, vote_avg))
                                    # Add some variation based on vote_count (more votes = more reliable)
                                    variation = np.random.normal(0, 0.3) * (1 - min(1.0, vote_count / 1000))
                                    rating = max(1.0, min(5.0, base_rating + variation))
                                    ratings_list.append({
                                        'userId': user_id,
                                        'movieId': movie_id,
                                        'rating': round(rating, 1),
                                        'timestamp': np.random.randint(1000000000, 1600000000)
                                    })
                except:
                    pass
        
        # Method 2: Additional users based on popularity
        popularity_users_start = len(genre_users) + 1
        n_popularity_users = 5
        
        for pop_user_id in range(popularity_users_start, popularity_users_start + n_popularity_users):
            # Select movies based on popularity
            popular_movies = self.movies_df.nlargest(200, 'popularity')
            for idx, row in popular_movies.iterrows():
                movie_id = row['id']
                vote_avg = row['vote_average']
                if pd.isna(vote_avg) or vote_avg <= 0:
                    continue
                
                # Different users have different preferences
                preference_factor = 0.8 + (pop_user_id - popularity_users_start) * 0.1
                rating = min(5.0, max(1.0, vote_avg * preference_factor + np.random.normal(0, 0.2)))
                ratings_list.append({
                    'userId': pop_user_id,
                    'movieId': movie_id,
                    'rating': round(rating, 1),
                    'timestamp': np.random.randint(1000000000, 1600000000)
                })
        
        # Method 3: Users based on release date periods
        if 'release_date' in self.movies_df.columns:
            date_users_start = popularity_users_start + n_popularity_users
            self.movies_df['release_year'] = pd.to_datetime(self.movies_df['release_date'], errors='coerce').dt.year
            year_ranges = [(1900, 1980), (1980, 2000), (2000, 2010), (2010, 2020), (2020, 2030)]
            
            for year_idx, (start_year, end_year) in enumerate(year_ranges):
                year_user_id = date_users_start + year_idx
                year_movies = self.movies_df[
                    (self.movies_df['release_year'] >= start_year) & 
                    (self.movies_df['release_year'] < end_year)
                ].head(150)
                
                for idx, row in year_movies.iterrows():
                    movie_id = row['id']
                    vote_avg = row['vote_average']
                    if pd.isna(vote_avg) or vote_avg <= 0:
                        continue
                    
                    rating = min(5.0, max(1.0, vote_avg + np.random.normal(0, 0.25)))
                    ratings_list.append({
                        'userId': year_user_id,
                        'movieId': movie_id,
                        'rating': round(rating, 1),
                        'timestamp': np.random.randint(1000000000, 1600000000)
                    })
        
        # Create ratings dataframe
        if ratings_list:
            self.ratings_df = pd.DataFrame(ratings_list)
            print(f"Created {len(self.ratings_df)} user-movie interactions")
        else:
            raise ValueError("Failed to create ratings from dataset")
        
        # Ensure movieId matches the id column
        self.movies_df['movieId'] = self.movies_df['id']
    
    def _preprocess(self):
        """Preprocess data for model training"""
        # Filter users and movies with minimum interactions
        min_user_ratings = 5
        min_movie_ratings = 5
        
        user_counts = self.ratings_df['userId'].value_counts()
        movie_counts = self.ratings_df['movieId'].value_counts()
        
        valid_users = user_counts[user_counts >= min_user_ratings].index
        valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
        
        self.ratings_df = self.ratings_df[
            (self.ratings_df['userId'].isin(valid_users)) &
            (self.ratings_df['movieId'].isin(valid_movies))
        ]
        
        # Create user and movie mappings
        self.user_to_idx = {user: idx for idx, user in enumerate(sorted(self.ratings_df['userId'].unique()))}
        self.movie_to_idx = {movie: idx for idx, movie in enumerate(sorted(self.ratings_df['movieId'].unique()))}
        self.idx_to_user = {idx: user for user, idx in self.user_to_idx.items()}
        self.idx_to_movie = {idx: movie for movie, idx in self.movie_to_idx.items()}
        
        # Create user-item matrix
        self._create_user_item_matrix()
        
    def _create_user_item_matrix(self):
        """Create sparse user-item rating matrix"""
        from scipy.sparse import csr_matrix
        
        n_users = len(self.user_to_idx)
        n_movies = len(self.movie_to_idx)
        
        rows = [self.user_to_idx[user] for user in self.ratings_df['userId']]
        cols = [self.movie_to_idx[movie] for movie in self.ratings_df['movieId']]
        values = self.ratings_df['rating'].values
        
        self.user_item_matrix = csr_matrix((values, (rows, cols)), shape=(n_users, n_movies))
        
    def get_train_test_split(self, test_size=0.2, random_state=42):
        """Split data into train and test sets"""
        train_df, test_df = train_test_split(
            self.ratings_df,
            test_size=test_size,
            random_state=random_state,
            stratify=None
        )
        return train_df, test_df
    
    def get_movie_info(self, movie_id):
        """Get movie information by movie ID"""
        if self.movies_df is not None:
            # Try both id and movieId columns
            movie_info = self.movies_df[(self.movies_df['id'] == movie_id) | (self.movies_df['movieId'] == movie_id)]
            if not movie_info.empty:
                row = movie_info.iloc[0]
                # Format genres
                genres_str = 'Unknown'
                try:
                    if 'genres' in row and pd.notna(row['genres']):
                        genres_data = row['genres']
                        if isinstance(genres_data, str):
                            try:
                                genres_list = ast.literal_eval(genres_data) if genres_data.startswith('[') else [genres_data]
                                if isinstance(genres_list, list):
                                    genre_names = []
                                    for g in genres_list:
                                        if isinstance(g, dict) and 'name' in g:
                                            genre_names.append(g['name'])
                                        elif isinstance(g, str):
                                            genre_names.append(g)
                                    genres_str = '|'.join(genre_names) if genre_names else 'Unknown'
                            except:
                                genres_str = str(genres_data)
                except:
                    pass
                
                return {
                    'movieId': int(row.get('id', movie_id)),
                    'title': str(row.get('title', f'Movie {movie_id}')),
                    'genres': genres_str,
                    'vote_average': float(row.get('vote_average', 0)),
                    'vote_count': int(row.get('vote_count', 0)),
                    'release_date': str(row.get('release_date', 'Unknown')),
                    'overview': str(row.get('overview', ''))[:200] if pd.notna(row.get('overview')) else ''
                }
        return {'movieId': movie_id, 'title': f'Movie {movie_id}', 'genres': 'Unknown'}

