# Movie Recommendation System

A comprehensive movie recommendation system that compares 4 different machine learning models and provides personalized recommendations using the best performing model.

## 🎯 Features

- **4 Recommendation Models**: GNN, SVD, SVD++, and NMF
- **Model Analysis**: Interactive visualizations comparing all models
- **Performance Metrics**: RMSE, MAE, Correlation, and Coverage
- **Movie Search**: Search-based recommendations
- **Best Model Selection**: Automatically selects and uses the best model
- **Flask Web Interface**: Modern, responsive UI

## 📊 Models Implemented

1. **Graph Neural Network (GNN)** - Captures complex user-item relationships through graph structure
2. **SVD (Singular Value Decomposition)** - Matrix factorization for latent factor modeling
3. **SVD++** - Enhanced SVD with implicit feedback (custom implementation)
4. **Non-negative Matrix Factorization (NMF)** - Non-negative factorization for interpretability

## 🚀 Quick Start

### Prerequisites

- Python 3.7 or higher
- TMDB Movies Dataset (`TMDB_movie_dataset_v11.csv`)

### Installation

1. **Clone or download the project**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Place your dataset:**
   - Place `TMDB_movie_dataset_v11.csv` in the `data/` directory

4. **Run the application:**
   ```bash
   python app.py
   ```

5. **Access the web interface:**
   - Open your browser and go to: `http://localhost:5000`

## 📁 Project Structure

```
Movie Recommendation System/
├── app.py                      # Flask application (main entry point)
├── data_loader.py             # Data loading and preprocessing
├── models.py                  # All 4 recommendation models
├── evaluator.py               # Model evaluation and comparison
├── visualizer.py              # Visualization generation
├── requirements.txt           # Python dependencies
├── templates/                 # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── analysis.html
│   └── recommendations.html
├── static/                    # Static files
│   └── plots/                # Generated visualization plots
├── data/                      # Dataset directory
│   └── TMDB_movie_dataset_v11.csv
└── saved_models/              # Saved trained models
    ├── SVD.pkl
    ├── SVD++.pkl
    ├── NMF.pkl
    ├── GNN.pkl
    ├── evaluator.pkl
    ├── best_model.pkl
    └── best_model_info.txt
```

## 🎬 Usage

### First Run

On the first run, the system will:
1. Load the TMDB dataset
2. Create user-movie interactions from dataset features
3. Train all 4 models (takes 10-30 minutes)
4. Evaluate and compare models
5. Save all models separately
6. Select and save the best model

**Note:** Subsequent runs are much faster (~30 seconds) as models are loaded from disk.

### Web Interface

#### Home Page
- Overview of the system
- Links to Analysis and Recommendations sections

#### Analysis Section
- **4 Accuracy Metrics Graphs**: RMSE, MAE, Correlation, Coverage
- **Model Comparison Points**: Two key points per model
- **Prediction Distribution**: Scatter plots for each model
- **Error Distribution**: Histogram of prediction errors
- **Coverage Comparison**: Model coverage percentages
- **Radar Chart**: Comprehensive performance comparison

#### Recommendations Section
- **Movie Search**: Type-ahead search for movies
- **Get Recommendations**: Returns 10 similar movies
- **Works for all movies**: Even movies without ratings use genre-based recommendations

## 📈 Model Evaluation Metrics

- **RMSE (Root Mean Squared Error)**: Lower is better - measures prediction accuracy
- **MAE (Mean Absolute Error)**: Lower is better - average prediction error
- **Correlation**: Higher is better (0-1) - how well predictions correlate with actual ratings
- **Coverage**: Higher is better (%) - percentage of items the model can predict

## 🔧 Configuration

### Model Parameters

Edit `app.py` in the `train_models()` function to adjust:
- `n_components=50` - Number of latent factors (SVD, NMF)
- `n_factors=50` - Number of factors (SVD++)
- `n_epochs=20` - Training epochs (SVD++)
- `embedding_dim=32` - Embedding dimension (GNN)
- `hidden_dim=64` - Hidden layer dimension (GNN)

### Performance Tuning

For faster training on large datasets:
- Reduce `n_components` to 20-30
- Reduce `n_epochs` to 10-15
- Reduce dataset size in `data_loader.py`

## 🐛 Troubleshooting

### Issue: ModuleNotFoundError
**Solution:** Install all dependencies
```bash
pip install -r requirements.txt
```

### Issue: Port 5000 already in use
**Solution:** Change port in `app.py` (line 563)
```python
app.run(debug=False, host='0.0.0.0', port=5001)
```

### Issue: Out of memory during training
**Solution:**
- Reduce model complexity (n_components, embedding_dim)
- Use smaller dataset sample
- Close other applications

### Issue: Recommendations taking too long
**Solution:** The system is optimized, but for very large datasets:
- The genre-based recommendations limit search to top 1000 movies
- Timeout is set to 30 seconds
- Try a different movie if one times out

### Issue: GNN model loading error
**Solution:** The system automatically retrains if loading fails. This is normal on first run or after PyTorch version changes.

## 📝 Dataset Format

The system expects `TMDB_movie_dataset_v11.csv` with columns:
- `id` - Movie ID
- `title` - Movie title
- `genres` - Movie genres (JSON format or pipe-separated)
- `vote_average` - Average rating
- `vote_count` - Number of votes
- `popularity` - Popularity score
- `release_date` - Release date

## 🎓 How It Works

1. **Data Loading**: Loads TMDB dataset and creates user-movie interactions
2. **User Creation**: Creates synthetic users based on:
   - Genre preferences
   - Popularity preferences
   - Release date preferences
3. **Model Training**: Trains 4 different models on the data
4. **Evaluation**: Evaluates each model using test data
5. **Best Model Selection**: Selects model with lowest RMSE
6. **Recommendations**: Uses best model or genre similarity for recommendations

## 🔒 Model Saving

All models are saved separately:
- Individual model files for each algorithm
- Best model saved separately for recommendations
- Evaluator results saved for analysis
- Models are automatically loaded on subsequent runs

## 🌐 API Endpoints

- `GET /` - Home page
- `GET /analysis` - Model analysis page
- `GET /recommendations` - Recommendations page
- `POST /api/search_movie` - Search movies by name
- `POST /api/recommend` - Get recommendations for a movie
- `GET /api/user_ratings/<user_id>` - Get user's rating history

## 📦 Dependencies

See `requirements.txt` for complete list. Key dependencies:
- Flask 3.0.0
- NumPy 1.24.3
- Pandas 2.0.3
- Scikit-learn 1.3.0
- PyTorch 2.0.1
- Torch-geometric 2.3.1
- Plotly 5.15.0

## 📄 License

This project is for educational purposes.

## 👤 Author

Movie Recommendation System - 2024

## 🙏 Acknowledgments

- TMDB for the movie dataset
- Open source ML libraries (scikit-learn, PyTorch, etc.)

---

**Note:** For detailed code explanations and flowcharts, see `explanation.txt`

