import requests
try:
    print("Stats Response:")
    print(requests.get('http://127.0.0.1:8000/stats').text)
    
    print("\nMovies Recs Response:")
    print(requests.get('http://127.0.0.1:8000/recommend/movies?user_id=1').text[:200])
    
    print("\nMusic Recs Response:")
    print(requests.get('http://127.0.0.1:8000/recommend/music?user_id=1').text[:200])
except Exception as e:
    print("Failed to reach server:", e)
