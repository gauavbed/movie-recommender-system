import streamlit as st
import pandas as pd
from models.recommender import MovieRecommender

# Set page config
st.set_page_config(page_title="Movie Recommender System", layout="wide")

# Cache the data loading and model initialization to make the app fast
@st.cache_resource
def load_recommender():
    return MovieRecommender(movies_path="data/movies.csv", ratings_path="data/ratings.csv")

# Load model
recommender = load_recommender()

# UI Setup
st.title("🎬 Movie Recommendation System")
st.write("A machine learning project showcasing Content-Based and Collaborative Filtering.")

# Create tabs for the two different approaches
tab1, tab2 = st.tabs(["Content-Based Filtering (By Movie)", "Collaborative Filtering (By User)"])

# ----------------- TAB 1: Content-Based Filtering -----------------
with tab1:
    st.subheader("Find Similar Movies")
    st.write("Select a movie you like, and we will recommend similar movies based on **Genres**.")
    
    # Dropdown for movies
    movie_list = recommender.movies_df['title'].tolist()
    selected_movie = st.selectbox("Type or select a movie:", movie_list)
    
    if st.button("Get Movie Recommendations"):
        with st.spinner('Calculating genre similarities...'):
            recs = recommender.get_content_based_recommendations(selected_movie, top_n=5)
            
            if not recs.empty:
                st.success(f"Because you liked **{selected_movie}**, you might enjoy:")
                # Format dataframe for better UI
                st.dataframe(recs, use_container_width=True, hide_index=True)
            else:
                st.error("Movie not found or error occurred.")

# ----------------- TAB 2: Collaborative Filtering -----------------
with tab2:
    st.subheader("User-Based Recommendations")
    st.write("Select a User ID. We will find similar users based on their **Rating History** and recommend movies they loved!")
    
    # Dropdown for users
    user_list = recommender.ratings_df['userId'].unique()
    selected_user = st.selectbox("Select a User ID:", user_list)
    
    if st.button("Get User Recommendations"):
        with st.spinner('Finding similar users and their favorite movies...'):
            recs = recommender.get_collaborative_recommendations(selected_user, top_n=5)
            
            if not recs.empty:
                st.success(f"Recommended for **User {selected_user}** based on similar users' tastes:")
                st.dataframe(recs, use_container_width=True, hide_index=True)
            else:
                st.warning("Not enough data to make recommendations for this user.")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Pandas and Streamlit.")