from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import sqlite3
import pickle
import numpy as np
import math

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")

print("Waiting for models to load... If this fails, make sure you ran train.py first!")
try:
    with open('movies_model.pkl', 'rb') as f:
        movies_data = pickle.load(f)
    print("Movies model loaded!")
    with open('music_model.pkl', 'rb') as f:
        music_data = pickle.load(f)
    print("Music model loaded.")
except Exception as e:
    print("Models not found. Please run train.py!")

def get_db():
    conn = sqlite3.connect('unirec.db')
    conn.row_factory = sqlite3.Row
    return conn

with get_db() as conn:
    conn.execute('''CREATE TABLE IF NOT EXISTS users
                    (id INTEGER PRIMARY KEY, username TEXT UNIQUE)''')
    conn.execute('''CREATE TABLE IF NOT EXISTS ratings
                    (id INTEGER PRIMARY KEY, user_id INTEGER, domain TEXT, item_id INTEGER, rating INTEGER)''')

class User(BaseModel):
    username: str

class Rating(BaseModel):
    user_id: int
    domain: str
    item_id: int
    rating: int

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.get("/stats")
def get_stats():
    return {
        "movies_rmse": round(movies_data.get('rmse', 0), 4) if 'rmse' in movies_data else None,
        "hybrid_active": movies_data.get('tfidf_matrix') is not None
    }

@app.get("/eda")
def get_eda():
    return movies_data.get('eda_stats', {})


@app.post("/register")
def register(user: User):
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("INSERT INTO users (username) VALUES (?)", (user.username,))
            user_id = cursor.lastrowid
            return {"user_id": user_id, "username": user.username}
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=400, detail="Username already exists")

@app.post("/login")
def login(user: User):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (user.username,))
        row = cursor.fetchone()
        if row:
            return {"user_id": row["id"], "username": row["username"]}
        else:
            raise HTTPException(status_code=404, detail="User not found")

@app.get("/items/{domain}")
def get_items(domain: str, user_id: int):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT item_id FROM ratings WHERE user_id = ? AND domain = ?", (user_id, domain))
        rated_items = {row["item_id"] for row in cursor.fetchall()}
    
    import random
    if domain == "movies":
        items = movies_data['movies_list']
    else:
        items = music_data['artists_list']
    
    sample = random.sample(items, min(200, len(items)))
    
    unrated = []
    for item in sample:
        item_id = item['movie_id'] if domain == "movies" else item['id']
        if item_id not in rated_items:
            unrated.append({
                "id": int(item_id),
                "title": str(item['title'] if domain == "movies" else item['name']),
                "subtitle": str(item['genres'] if domain == "movies" else "")
            })
            if len(unrated) >= 10:
                break
    return {"items": unrated}

@app.post("/ratings")
def add_rating(r: Rating):
    with get_db() as conn:
        conn.execute("INSERT INTO ratings (user_id, domain, item_id, rating) VALUES (?, ?, ?, ?)",
                     (r.user_id, r.domain, r.item_id, r.rating))
    return {"status": "success"}

@app.get("/recommend/{domain}")
def recommend(domain: str, user_id: int):
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT item_id, rating FROM ratings WHERE user_id = ? AND domain = ?", (user_id, domain))
        user_ratings = cursor.fetchall()
    
    if len(user_ratings) < 5:
         return {"recommendations": [], "msg": f"Need at least 5 ratings. You have {len(user_ratings)}."}

    data = movies_data if domain == "movies" else music_data
    item_id_key = 'movie_id' if domain == "movies" else 'id'
    item_name_key = 'title' if domain == "movies" else 'name'
    item_sub_key = 'genres' if domain == "movies" else ''

    n_items = len(data['idx2movie']) if domain == 'movies' else len(data['idx2artist'])
    item2idx = data['movie2idx'] if domain == 'movies' else data['artist2idx']
    
    user_vec = np.zeros(n_items)
    for r in user_ratings:
        if r['item_id'] in item2idx:
            idx = item2idx[r['item_id']]
            val = r['rating']
            if domain == 'music':
                val = math.log1p(val * 10)
            user_vec[idx] = val

    emb = data['item_embeddings']
    user_latent = user_vec @ emb
    cf_scores = emb @ user_latent
    
    scores = cf_scores.copy()
    
    # --- Feature 1: Hybrid Recommendation Engine ---
    tfidf_matrix = data.get('tfidf_matrix')
    if domain == "movies" and tfidf_matrix is not None:
        from sklearn.metrics.pairwise import linear_kernel
        # Find indices of movies the user really liked
        high_rated_idx = [item2idx[r['item_id']] for r in user_ratings if r['rating'] >= 4 and r['item_id'] in item2idx]
        if high_rated_idx:
            # Create a combined TF-IDF profile for the user based on their favorite movies
            user_tfidf = np.asarray(tfidf_matrix[high_rated_idx].mean(axis=0))
            cb_scores = linear_kernel(user_tfidf, tfidf_matrix).flatten()
            
            # Normalize scores to combine them effectively
            if cb_scores.max() > 0: cb_scores = cb_scores / cb_scores.max()
            if cf_scores.max() > 0: cf_scores = cf_scores / cf_scores.max()
            
            # Blend 70% Matrix Factorization + 30% Content-Based
            scores = (cf_scores * 0.7) + (cb_scores * 0.3)
    
    for r in user_ratings:
        if r['item_id'] in item2idx:
            idx = item2idx[r['item_id']]
            scores[idx] = -np.inf
            
    top_indices = np.argsort(scores)[-10:][::-1]
    
    recs = []
    items_list = data['movies_list'] if domain == 'movies' else data['artists_list']
    idx2item = data['idx2movie'] if domain == 'movies' else data['idx2artist']
    item_dict = {item[item_id_key]: item for item in items_list}
    
    # --- Feature 2: Explainable AI (XAI) ---
    from sklearn.metrics.pairwise import cosine_similarity
    liked_items = [r for r in user_ratings if r['rating'] >= 4 and r['item_id'] in item2idx]
    
    for idx in top_indices:
        item_id = idx2item[idx]
        item = item_dict[item_id]
        
        explanation = "Great match based on your taste profile"
        if liked_items:
            rec_emb = emb[idx].reshape(1, -1)
            best_sim = -1
            best_reason = None
            for lr in liked_items:
                lr_idx = item2idx[lr['item_id']]
                lr_emb = emb[lr_idx].reshape(1, -1)
                sim = cosine_similarity(rec_emb, lr_emb)[0][0]
                if sim > best_sim:
                    best_sim = sim
                    best_reason = item_dict[lr['item_id']][item_name_key]
            
            # Set a high threshold for explanation similarity
            if best_reason and best_sim > 0.4:
                explanation = f"Because you loved {best_reason}"
        
        recs.append({
            "id": int(item_id),
            "title": str(item[item_name_key]),
            "subtitle": str(item.get(item_sub_key, "")) if isinstance(item, dict) else "",
            "explanation": explanation
        })
        
    return {"recommendations": recs}
    
# End of file
