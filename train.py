import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
import pickle
import math

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.feature_extraction.text import TfidfVectorizer

def train_movies():
    print("Training Movies...")
    movies = pd.read_csv('ml-1m/movies.dat', sep='::', engine='python', names=['movie_id', 'title', 'genres'], encoding='latin-1')
    ratings = pd.read_csv('ml-1m/ratings.dat', sep='::', engine='python', names=['user_id', 'movie_id', 'rating', 'timestamp'])
    
    # Create internal mapping
    unique_movies = movies['movie_id'].unique()
    movie2idx = {mid: i for i, mid in enumerate(unique_movies)}
    idx2movie = {i: mid for i, mid in enumerate(unique_movies)}
    
    unique_users = ratings['user_id'].unique()
    user2idx = {uid: i for i, uid in enumerate(unique_users)}
    
    # Filter ratings
    ratings = ratings[ratings['movie_id'].isin(unique_movies)]
    
    # --- Feature 3: Evaluation Metric (RMSE) ---
    print("Evaluating SVD Model...")
    train_data, test_data = train_test_split(ratings, test_size=0.2, random_state=42)
    
    row_train = train_data['movie_id'].map(movie2idx).values
    col_train = train_data['user_id'].map(user2idx).values
    matrix_train = sp.csr_matrix((train_data['rating'].values, (row_train, col_train)), shape=(len(unique_movies), len(unique_users)))
    
    svd = TruncatedSVD(n_components=50, random_state=42)
    item_embeddings = svd.fit_transform(matrix_train) # shape: (N_movies, 50)
    user_embeddings = svd.components_.T # shape (N_users, 50)
    
    # Predict on test set
    test_rows = test_data['movie_id'].map(movie2idx).values
    test_cols = test_data['user_id'].map(user2idx).values
    pred = np.sum(item_embeddings[test_rows] * user_embeddings[test_cols], axis=1)
    
    # Calculate RMSE
    rmse = math.sqrt(mean_squared_error(test_data['rating'].values, pred))
    print(f"Matrix Factorization RMSE: {rmse:.4f}")
    
    # --- Feature 1: Hybrid AI (Content-Based) ---
    print("Building Content-Based TF-IDF matrix...")
    movies['genres_clean'] = movies['genres'].fillna('').str.replace('|', ' ')
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['genres_clean'])

    from collections import Counter
    import re
    
    # Build FULL model for production
    row = ratings['movie_id'].map(movie2idx).values
    col = ratings['user_id'].map(user2idx).values
    matrix = sp.csr_matrix((ratings['rating'].values, (row, col)), shape=(len(unique_movies), len(unique_users)))
    final_item_embeddings = svd.fit_transform(matrix)
    
    print("Precomputing Advanced EDA Stats...")
    # 1. Rating Distribution
    rating_counts = ratings['rating'].value_counts().sort_index().to_dict()
    
    # 2. Genre Distribution
    all_genres = []
    for g in movies['genres_clean']:
        all_genres.extend(g.split())
    genre_counts = dict(Counter(all_genres).most_common(8))
    
    # 3. Movies per Decade
    def extract_year(title):
        m = re.search(r'\((\d{4})\)', str(title))
        return int(m.group(1)) if m else None
    
    movies['year'] = movies['title'].apply(extract_year)
    movies['decade'] = (movies['year'] // 10) * 10
    decade_dist = movies['decade'].dropna().value_counts().sort_index()
    decade_dist = {f"{int(k)}s": int(v) for k, v in decade_dist.to_dict().items()}
    
    # 4. Top Rated Movies (>500 reviews)
    movie_stats = ratings.groupby('movie_id').agg({'rating': ['mean', 'count']})
    movie_stats.columns = ['mean', 'count']
    top_movies = movie_stats[movie_stats['count'] >= 500].sort_values('mean', ascending=False).head(10)
    top_movie_names = [movies[movies['movie_id'] == mid]['title'].values[0] for mid in top_movies.index]
    top_movies_dict = {
        'titles': top_movie_names,
        'scores': [round(x, 2) for x in top_movies['mean'].values]
    }
    
    eda_stats = {
        'ratings': rating_counts, 
        'top_genres': genre_counts,
        'decades': decade_dist,
        'top_movies': top_movies_dict
    }

    with open('movies_model.pkl', 'wb') as f:
        pickle.dump({
            'item_embeddings': final_item_embeddings,
            'eda_stats': eda_stats,
            'tfidf_matrix': tfidf_matrix,
            'rmse': rmse,
            'movie2idx': movie2idx,
            'idx2movie': idx2movie,
            'movies_list': movies.to_dict(orient='records')
        }, f)
    print("Saved movies_model.pkl")

def train_music():
    print("Training Music...")
    artists = pd.read_csv('hetrec2011-lastfm-2k/artists.dat', sep='\t', usecols=['id', 'name'], encoding='utf-8')
    user_artists = pd.read_csv('hetrec2011-lastfm-2k/user_artists.dat', sep='\t')
    
    unique_artists = artists['id'].unique()
    artist2idx = {aid: i for i, aid in enumerate(unique_artists)}
    idx2artist = {i: aid for i, aid in enumerate(unique_artists)}
    
    unique_users = user_artists['userID'].unique()
    user2idx = {uid: i for i, uid in enumerate(unique_users)}
    
    user_artists = user_artists[user_artists['artistID'].isin(unique_artists)]
    
    row = user_artists['artistID'].map(artist2idx).values
    col = user_artists['userID'].map(user2idx).values
    
    # apply log transform to weights to reduce skew
    data = user_artists['weight'].apply(lambda x: math.log1p(x)).values
    
    matrix = sp.csr_matrix((data, (row, col)), shape=(len(unique_artists), len(unique_users)))
    
    svd = TruncatedSVD(n_components=50, random_state=42)
    item_embeddings = svd.fit_transform(matrix)
    
    with open('music_model.pkl', 'wb') as f:
        pickle.dump({
            'item_embeddings': item_embeddings,
            'artist2idx': artist2idx,
            'idx2artist': idx2artist,
            'artists_list': artists.to_dict(orient='records')
        }, f)
    print("Saved music_model.pkl")

if __name__ == "__main__":
    train_movies()
    train_music()
