import sqlite3
import pickle
import numpy as np
import traceback

try:
    with open('movies_model.pkl', 'rb') as f: movies_data = pickle.load(f)
    print("Loaded data")

    user_ratings = [{'item_id': 1, 'rating': 5, 'domain': 'movies'}, {'item_id': 2, 'rating': 4, 'domain': 'movies'}, {'item_id': 3, 'rating': 4, 'domain': 'movies'}, {'item_id': 4, 'rating': 4, 'domain': 'movies'}, {'item_id': 5, 'rating': 4, 'domain': 'movies'}]
    domain = 'movies'
    data = movies_data
    item2idx = data['movie2idx']
    n_items = len(item2idx)
    user_vec = np.zeros(n_items)
    for r in user_ratings:
        if r['item_id'] in item2idx:
            idx = item2idx[r['item_id']]
            user_vec[idx] = r['rating']

    emb = data['item_embeddings']
    user_latent = user_vec @ emb
    cf_scores = emb @ user_latent
    scores = cf_scores.copy()

    tfidf_matrix = data.get('tfidf_matrix')
    if tfidf_matrix is not None:
        from sklearn.metrics.pairwise import linear_kernel
        high_rated_idx = [item2idx[r['item_id']] for r in user_ratings if r['rating'] >= 4 and r['item_id'] in item2idx]
        user_tfidf = np.asarray(tfidf_matrix[high_rated_idx].mean(axis=0))
        cb_scores = linear_kernel(user_tfidf, tfidf_matrix).flatten()
        if cb_scores.max() > 0: cb_scores = cb_scores / cb_scores.max()
        if cf_scores.max() > 0: cf_scores = cf_scores / cf_scores.max()
        scores = (cf_scores * 0.7) + (cb_scores * 0.3)
        
    top_indices = np.argsort(scores)[-10:][::-1]
    items_list = data['movies_list'] 
    idx2item = data['idx2movie'] 
    item_dict = {item['movie_id']: item for item in items_list}
    
    from sklearn.metrics.pairwise import cosine_similarity
    liked_items = [r for r in user_ratings if r['rating'] >= 4 and r['item_id'] in item2idx]
    
    for idx in top_indices:
        item_id = idx2item[idx]
        item = item_dict[item_id]
        explanation = "Great match"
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
                    best_reason = item_dict[lr['item_id']]['title']
            if best_reason and best_sim > 0.4:
                explanation = f"Because you loved {best_reason}"
    print("Success!")
except Exception as e:
    traceback.print_exc()
