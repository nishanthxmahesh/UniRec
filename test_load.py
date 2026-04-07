import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time

# --- Movies ---
start = time.time()
print("Loading movies...")
movies = pd.read_csv('ml-1m/movies.dat', sep='::', engine='python', names=['movie_id', 'title', 'genres'], encoding='latin-1')
ratings = pd.read_csv('ml-1m/ratings.dat', sep='::', engine='python', names=['user_id', 'movie_id', 'rating', 'timestamp'])
user_item = ratings.pivot(index='movie_id', columns='user_id', values='rating').fillna(0)
print("Data pivoted...")
sim_movies = cosine_similarity(user_item)
print(f"Movies done in {time.time() - start:.2f}s")
print("sim_movies shape:", sim_movies.shape)

# --- Music ---
start = time.time()
print("Loading music...")
artists = pd.read_csv('hetrec2011-lastfm-2k/artists.dat', sep='\t', usecols=['id', 'name'], encoding='utf-8')
user_artists = pd.read_csv('hetrec2011-lastfm-2k/user_artists.dat', sep='\t')
import math
user_artists['weight'] = user_artists['weight'].apply(lambda x: math.log1p(x))
music_user_item = user_artists.pivot(index='artistID', columns='userID', values='weight').fillna(0)
print("Data pivoted...")
sim_music = cosine_similarity(music_user_item)
print(f"Music done in {time.time() - start:.2f}s")
print("sim_music shape:", sim_music.shape)

