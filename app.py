import streamlit as st
import pandas as pd
import pickle
import os
import requests
import numpy as np
import gdown
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- CONFIGURATION ---
st.set_page_config(
    page_title="Advanced Bollywood Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Your personal OMDb API key
OMDB_API_KEY = "74a7aaed"
MODEL_PATH = "model.pkl"
MOVIES_CSV_PATH = "movies.csv"
FALLBACK_POSTER = "https://png.pngtree.com/thumb_back/fh260/back_our/20190622/ourmid/pngtree-minimalist-film-festival-film-and-tv-movie-poster-image_220289.jpg"

# Google Drive model file settings
GOOGLE_DRIVE_FILE_ID = "1_qYx-jdSZYMAH_vhZYkezJ2_JtjZaEGe"  # Your actual Google Drive file ID
GOOGLE_DRIVE_URL = f"https://drive.google.com/uc?id={GOOGLE_DRIVE_FILE_ID}"

def download_model_from_drive():
    """Download model from Google Drive if not present locally"""
    if not os.path.exists(MODEL_PATH):
        st.info("🔄 Downloading model from Google Drive... This may take a few minutes.")
        try:
            with st.spinner("Downloading recommendation model..."):
                gdown.download(GOOGLE_DRIVE_URL, MODEL_PATH, quiet=False)
            st.success("✅ Model downloaded successfully!")
        except Exception as e:
            st.error(f"❌ Failed to download model: {str(e)}")
            st.error("Please check the Google Drive file ID and make sure the file is publicly accessible.")
            st.stop()
    return MODEL_PATH

# --- ADVANCED MOVIE RECOMMENDER CLASS ---
class AdvancedMovieRecommender:
    def __init__(self, movies_df, similarity_matrix, original_df=None):
        self.movies_df = movies_df
        self.similarity_matrix = similarity_matrix
        self.original_df = original_df if original_df is not None else pd.read_csv(MOVIES_CSV_PATH)
        self.user_preferences = {}
        
    def content_based_recommend(self, movie_name, num_recommendations=5, min_rating=6.0):
        """Enhanced content-based recommendation with rating filtering"""
        try:
            movie_index = self.movies_df[self.movies_df['movie_name'] == movie_name].index[0]
            distances = self.similarity_matrix[movie_index]
            movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])
            
            recommendations = []
            for i, (idx, score) in enumerate(movies_list[1:]):
                movie_data = self.movies_df.iloc[idx]
                
                # Convert rating to float for comparison
                try:
                    movie_rating = float(movie_data.rating)
                    if movie_rating >= min_rating:
                        recommendations.append({
                            'movie_name': movie_data.movie_name,
                            'year': movie_data.year,
                            'rating': movie_rating,
                            'similarity_score': round(score, 3),
                            'index': idx
                        })
                except (ValueError, TypeError):
                    continue
                
                if len(recommendations) >= num_recommendations:
                    break
                    
            return recommendations
            
        except (IndexError, KeyError):
            return f"Movie '{movie_name}' not found in database"
    
    def popularity_weighted_recommend(self, movie_name, num_recommendations=5, popularity_weight=0.3):
        """Recommendation with popularity weighting based on ratings"""
        content_recs = self.content_based_recommend(movie_name, num_recommendations * 2)
        
        if isinstance(content_recs, str):
            return content_recs
            
        for rec in content_recs:
            popularity_score = rec['rating'] / 10.0
            rec['weighted_score'] = (1 - popularity_weight) * rec['similarity_score'] + popularity_weight * popularity_score
        
        weighted_recs = sorted(content_recs, key=lambda x: x['weighted_score'], reverse=True)
        return weighted_recs[:num_recommendations]
    
    def genre_based_recommend(self, preferred_genres, num_recommendations=5, min_rating=6.5):
        """Recommend movies based on preferred genres"""
        genre_matches = []
        for idx, row in self.original_df.iterrows():
            if isinstance(row['genre'], str) and not pd.isna(row['rating']):
                try:
                    movie_genres = [g.strip().lower() for g in row['genre'].split(',')]
                    preferred_lower = [g.lower() for g in preferred_genres]
                    
                    overlap = len(set(movie_genres) & set(preferred_lower))
                    movie_rating = float(row['rating'])
                    if overlap > 0 and movie_rating >= min_rating:
                        genre_matches.append({
                            'movie_name': row['movie_name'],
                            'year': row['year'],
                            'rating': movie_rating,
                            'genre': row['genre'],
                            'genre_match_score': overlap / len(preferred_lower),
                            'director': row['director'],
                            'cast': row['cast']
                        })
                except (ValueError, TypeError):
                    continue
        
        genre_matches.sort(key=lambda x: (x['genre_match_score'], x['rating']), reverse=True)
        return genre_matches[:num_recommendations]
    
    def director_based_recommend(self, director_name, num_recommendations=5, min_rating=6.0):
        """Recommend movies by the same director"""
        director_movies = []
        for idx, row in self.original_df.iterrows():
            if isinstance(row['director'], str) and director_name.lower() in row['director'].lower():
                try:
                    movie_rating = float(row['rating'])
                    if not pd.isna(row['rating']) and movie_rating >= min_rating:
                        director_movies.append({
                            'movie_name': row['movie_name'],
                            'year': row['year'],
                            'rating': movie_rating,
                            'genre': row['genre'],
                            'director': row['director']
                        })
                except (ValueError, TypeError):
                    continue
        
        director_movies.sort(key=lambda x: x['rating'], reverse=True)
        return director_movies[:num_recommendations]

# --- DATA LOADING ---
@st.cache_resource
def load_model_and_data():
    """Loads the model and creates advanced recommender"""
    # Download model from Google Drive if needed
    model_path = download_model_from_drive()
    
    if not os.path.exists(model_path):
        st.error(f"Model file not found! Please check the Google Drive link.")
        st.stop()
    
    if not os.path.exists(MOVIES_CSV_PATH):
        st.error(f"Movies CSV file not found! Please ensure '{MOVIES_CSV_PATH}' exists.")
        st.stop()
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    original_df = pd.read_csv(MOVIES_CSV_PATH)
    
    # Handle missing ratings
    original_df['rating'] = pd.to_numeric(original_df['rating'], errors='coerce')
    original_df = original_df.dropna(subset=['rating'])
    
    recommender = AdvancedMovieRecommender(
        model_data['data'], 
        model_data['similarity'],
        original_df
    )
    
    return model_data['data'], model_data['similarity'], recommender, original_df

# Load data and model
df, similarity_matrix, advanced_recommender, original_df = load_model_and_data()

# --- HELPER FUNCTIONS ---
def get_poster_url(movie_name, fallback_url=None):
    """Fetches the movie poster URL from OMDb API with fallback to CSV data"""
    # First try to get from original CSV
    if fallback_url and fallback_url != "Not Available" and pd.notna(fallback_url):
        return fallback_url
    
    # Then try OMDb API
    try:
        clean_name = movie_name.split('(')[0].strip()
        api_url = f"http://www.omdbapi.com/?apikey={OMDB_API_KEY}&t={clean_name}"
        response = requests.get(api_url, timeout=5)
        response.raise_for_status()
        data = response.json()
        if data.get("Response") == "True" and data.get("Poster") != "N/A":
            return data["Poster"]
    except:
        pass
    
    return FALLBACK_POSTER

def get_movie_details(movie_name):
    """Get detailed movie information from original dataset"""
    movie_info = original_df[original_df['movie_name'] == movie_name]
    if not movie_info.empty:
        movie = movie_info.iloc[0]
        return {
            'poster_url': movie.get('poster_url', 'Not Available'),
            'genre': movie.get('genre', 'Unknown'),
            'director': movie.get('director', 'Unknown'),
            'cast': movie.get('cast', 'Unknown'),
            'overview': movie.get('overview', 'No overview available'),
            'year': movie.get('year', 'Unknown'),
            'rating': movie.get('rating', 'N/A')
        }
    return None

def display_movie_cards(recommendations, title="Recommendations"):
    """Display movie recommendations in a card format"""
    st.subheader(title)
    
    if not recommendations:
        st.warning("No recommendations found.")
        return
    
    # Display in rows of 5
    num_movies = len(recommendations)
    rows = (num_movies + 4) // 5
    
    for row in range(rows):
        cols = st.columns(5)
        for col_idx in range(5):
            movie_idx = row * 5 + col_idx
            if movie_idx < num_movies:
                rec = recommendations[movie_idx]
                movie_details = get_movie_details(rec['movie_name'])
                
                with cols[col_idx]:
                    # Get poster URL
                    poster_url = FALLBACK_POSTER
                    if movie_details:
                        poster_url = get_poster_url(rec['movie_name'], movie_details['poster_url'])
                    
                    st.image(poster_url, use_container_width=True)
                    st.markdown(f"**{rec['movie_name']}**")
                    st.caption(f"⭐ {rec['rating']}/10")
                    st.caption(f"📅 {rec['year']}")
                    
                    if 'similarity_score' in rec:
                        st.caption(f"🎯 Match: {rec['similarity_score']:.2f}")
                    if 'weighted_score' in rec:
                        st.caption(f"⚖️ Score: {rec['weighted_score']:.2f}")
                    if 'genre_match_score' in rec:
                        st.caption(f"🎭 Genre: {rec['genre_match_score']:.2f}")

# --- STREAMLIT UI ---
st.title("🎬 Advanced Bollywood Movie Recommender System")
st.markdown("""
This advanced system offers multiple recommendation techniques:
- **Content-Based**: Based on movie features (plot, genre, director, cast)
- **Popularity-Weighted**: Combines similarity with movie ratings
- **Genre-Based**: Find movies by preferred genres
- **Director-Based**: Movies by your favorite directors
- **Hybrid**: Combines multiple approaches for best results
""")

# Sidebar for recommendation type selection
st.sidebar.title("🎯 Recommendation Settings")
recommendation_type = st.sidebar.selectbox(
    "Choose Recommendation Type:",
    ["Content-Based", "Popularity-Weighted", "Genre-Based", "Director-Based", "Hybrid"]
)

# Common settings
num_recommendations = st.sidebar.slider("Number of Recommendations", 3, 10, 5)
min_rating = st.sidebar.slider("Minimum Rating", 1.0, 10.0, 6.0, 0.5)

# Main content area
if recommendation_type == "Content-Based":
    st.header("🎭 Content-Based Recommendations")
    selected_movie = st.selectbox(
        "Select a movie you like:",
        df['movie_name'].values
    )
    
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Finding similar movies..."):
            recommendations = advanced_recommender.content_based_recommend(
                selected_movie, num_recommendations, min_rating
            )
            if isinstance(recommendations, list):
                display_movie_cards(recommendations, f"Movies similar to '{selected_movie}'")
            else:
                st.error(recommendations)

elif recommendation_type == "Popularity-Weighted":
    st.header("⚖️ Popularity-Weighted Recommendations")
    selected_movie = st.selectbox(
        "Select a movie you like:",
        df['movie_name'].values
    )
    popularity_weight = st.slider("Popularity Weight", 0.0, 1.0, 0.3, 0.1)
    
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Calculating weighted recommendations..."):
            recommendations = advanced_recommender.popularity_weighted_recommend(
                selected_movie, num_recommendations, popularity_weight
            )
            if isinstance(recommendations, list):
                display_movie_cards(recommendations, f"Weighted recommendations for '{selected_movie}'")
            else:
                st.error(recommendations)

elif recommendation_type == "Genre-Based":
    st.header("🎭 Genre-Based Recommendations")
    
    # Get unique genres
    all_genres = set()
    for genre_str in original_df['genre'].dropna():
        if isinstance(genre_str, str):
            genres = [g.strip() for g in genre_str.split(',')]
            all_genres.update(genres)
    
    selected_genres = st.multiselect(
        "Select your favorite genres:",
        sorted(list(all_genres)),
        default=["Action", "Drama"]
    )
    
    if st.button("Get Recommendations", type="primary") and selected_genres:
        with st.spinner("Finding movies by genre..."):
            recommendations = advanced_recommender.genre_based_recommend(
                selected_genres, num_recommendations, min_rating
            )
            display_movie_cards(recommendations, f"Movies for genres: {', '.join(selected_genres)}")

elif recommendation_type == "Director-Based":
    st.header("🎥 Director-Based Recommendations")
    
    # Get unique directors
    all_directors = set()
    for director_str in original_df['director'].dropna():
        if isinstance(director_str, str):
            directors = [d.strip() for d in director_str.split(',')]
            all_directors.update(directors)
    
    selected_director = st.selectbox(
        "Select a director:",
        sorted(list(all_directors))
    )
    
    if st.button("Get Recommendations", type="primary"):
        with st.spinner("Finding movies by director..."):
            recommendations = advanced_recommender.director_based_recommend(
                selected_director, num_recommendations, min_rating
            )
            display_movie_cards(recommendations, f"Movies by {selected_director}")

elif recommendation_type == "Hybrid":
    st.header("🌟 Hybrid Recommendations")
    st.write("Combine multiple recommendation approaches for the best results!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Movie Preference")
        use_movie = st.checkbox("Include movie-based recommendations")
        selected_movie = None
        if use_movie:
            selected_movie = st.selectbox("Select a movie:", df['movie_name'].values)
    
    with col2:
        st.subheader("Genre Preference")
        use_genre = st.checkbox("Include genre-based recommendations")
        selected_genres = None
        if use_genre:
            all_genres = set()
            for genre_str in original_df['genre'].dropna():
                if isinstance(genre_str, str):
                    genres = [g.strip() for g in genre_str.split(',')]
                    all_genres.update(genres)
            selected_genres = st.multiselect("Select genres:", sorted(list(all_genres)))
    
    if st.button("Get Hybrid Recommendations", type="primary"):
        if not use_movie and not use_genre:
            st.warning("Please select at least one recommendation type!")
        else:
            with st.spinner("Generating hybrid recommendations..."):
                all_recs = []
                
                if use_movie and selected_movie:
                    movie_recs = advanced_recommender.popularity_weighted_recommend(
                        selected_movie, num_recommendations//2 + 1, 0.3
                    )
                    if isinstance(movie_recs, list):
                        for rec in movie_recs:
                            rec['source'] = 'Movie-based'
                        all_recs.extend(movie_recs)
                
                if use_genre and selected_genres:
                    genre_recs = advanced_recommender.genre_based_recommend(
                        selected_genres, num_recommendations//2 + 1, min_rating
                    )
                    for rec in genre_recs:
                        rec['source'] = 'Genre-based'
                        rec['similarity_score'] = rec.get('genre_match_score', 0)
                    all_recs.extend(genre_recs)
                
                # Remove duplicates and sort
                unique_recs = {}
                for rec in all_recs:
                    movie_name = rec['movie_name']
                    if movie_name not in unique_recs:
                        unique_recs[movie_name] = rec
                
                final_recs = list(unique_recs.values())
                final_recs.sort(key=lambda x: x.get('similarity_score', 0), reverse=True)
                final_recs = final_recs[:num_recommendations]
                
                display_movie_cards(final_recs, "Hybrid Recommendations")

# --- FOOTER ---
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
<p>🎬 Built with Streamlit | 🎯 Advanced ML Algorithms | 🎭 Bollywood Movies Database</p>
</div>
""", unsafe_allow_html=True)
