# 🎬 UniRec AI Engine

UniRec is an advanced Recommendation System built for your Data Mining lab project. It leverages Collaborative Filtering via Matrix Factorization to suggest highly personalized movies and artists based on user taste profiles.

> [!TIP]
> **To start the project locally:**
> 1. Run `pip install -r requirements.txt`
> 2. Run `python train.py` (First time only: This takes the raw `1M` and `2K` datasets and builds the Matrix Embeddings. It creates `movies_model.pkl` and `music_model.pkl`)
> 3. Run `uvicorn app:app --reload`
> 4. Go to [http://127.0.0.1:8000](http://127.0.0.1:8000)

## 📌 Features Added for Exceptional Quality
1. **Dynamic "WOW" Interface**: Fully custom-built Vanilla CSS UI utilizing glassmorphism, glowing gradients, hover-state micro-animations, and dynamic rendering.
2. **Matrix Factorization Engine**: Implemented `TruncatedSVD` from Scikit-Learn to approximate user-item interactions in a lower-dimensional latent space. This is a massive plus for data mining projects!
3. **Dual Domain Capability**: The app handles explicit feedback (1-5 ratings for movies) AND implicit feedback (play weights mapped via `log1p` for music).
4. **Instant Fast Inference**: Model training is done asynchronously prior to server startup. Real-time recommendation inference is simply a dot product of vectors (`user_profile @ item_embeddings`), meaning responses take `< 0.01` seconds.
5. **SQLite Tracking**: Users, preferences, and ratings persist locally seamlessly handling the "cold start" and incremental rating feedback loops.

## 🧠 How The ML Works

When `train.py` runs, it builds a massive Sparse Matrix of `Ratings (Items x Users)`. 
Using **Singular Value Decomposition (SVD)**, we reduce this matrix into 50 latent dimensions.
$$R \approx U \Sigma V^T$$
We take the left singular vectors $U$ as our **Item Embeddings**.

When a user rates items, we construct their rating vector $u$. To find their profile in latent space, we project their ratings into the embedding space:
`user_latent_profile = u @ item_embeddings`

Finally, we find the closest items to their profile by taking the dot product again:
`scores = item_embeddings @ user_latent_profile`

This elegantly ranks all non-rated items in the database instantaneously, pushing titles like *Star Wars* or *Princess Bride* straight to the top if they loved similar cinematic styles.

## 📂 Project Structure

- `app.py`: The FastAPI server containing all endpoints and inference logic.
- `train.py`: The offline training script that parses Data (.dat files) and pickles the SVD Item Embeddings.
- `static/`: Contains the pure frontend files `index.html`, `style.css`, and `script.js`.
- `data/`: Extracted directories containing dataset internals (ml-1m and hetrec).
