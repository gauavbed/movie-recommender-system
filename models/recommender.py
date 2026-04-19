import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class MovieRecommender:
    def __init__(self, movies_path, ratings_path):
        """Load datasets upon initialization."""
        self.movies_df = pd.read_csv(movies_path)
        self.ratings_df = pd.read_csv(ratings_path)
        
    def get_content_based_recommendations(self, movie_title, top_n=5):
        """
        Recommends movies based on Genre similarity (Content-Based)
        """
        # 1. Check if movie exists
        if movie_title not in self.movies_df['title'].values:
            return pd.DataFrame()

        # 2. Convert genres into a matrix of 0s and 1s (One-Hot Encoding)
        # 'Action|Adventure' becomes Action: 1, Adventure: 1
        genres_matrix = self.movies_df['genres'].str.get_dummies('|')
        
        # 3. Calculate Cosine Similarity between all movies based on genres
        # This creates a matrix comparing every movie to every other movie
        cosine_sim = cosine_similarity(genres_matrix, genres_matrix)
        
        # 4. Find the index of the selected movie
        idx = self.movies_df[self.movies_df['title'] == movie_title].index[0]
        
        # 5. Get similarity scores for this movie, enumerate to keep track of indices
        sim_scores = list(enumerate(cosine_sim[idx]))
        
        # 6. Sort movies based on similarity scores in descending order
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        
        # 7. Get top N similar movies (skip index 0 because it's the movie itself)
        top_movie_indices = [i[0] for i in sim_scores[1:top_n+1]]
        
        # 8. Return the selected columns
        return self.movies_df.iloc[top_movie_indices][['title', 'genres']]

    def get_collaborative_recommendations(self, user_id, top_n=5):
        """
        Recommends movies based on similar users' ratings (Collaborative)
        """
        # 1. Create a User-Movie Matrix (Rows: Users, Columns: Movies, Values: Ratings)
        user_movie_matrix = self.ratings_df.pivot_table(
            index='userId', 
            columns='movieId', 
            values='rating'
        )
        
        # 2. Fill missing ratings with 0 (assuming unrated means 0 for math simplicity)
        user_movie_matrix = user_movie_matrix.fillna(0)
        
        # 3. Check if user exists in our matrix
        if user_id not in user_movie_matrix.index:
            return pd.DataFrame()

        # 4. Calculate Cosine Similarity between all users
        user_sim = cosine_similarity(user_movie_matrix)
        user_sim_df = pd.DataFrame(user_sim, index=user_movie_matrix.index, columns=user_movie_matrix.index)
        
        # 5. Find the top 5 most similar users to the target user
        similar_users = user_sim_df[user_id].sort_values(ascending=False)[1:6] 
        
        # 6. Get movies the target user has already watched (to not recommend them again)
        target_user_watched = set(self.ratings_df[self.ratings_df['userId'] == user_id]['movieId'])
        
        recommendations = set()
        
        # 7. Loop through similar users to find movies they liked
        for sim_user_id, sim_score in similar_users.items():
            # Get movies the similar user rated 4.0 or higher
            sim_user_movies = self.ratings_df[
                (self.ratings_df['userId'] == sim_user_id) & 
                (self.ratings_df['rating'] >= 4.0)
            ]
            
            for _, row in sim_user_movies.iterrows():
                movie_id = row['movieId']
                # If target user hasn't watched it, add to recommendations
                if movie_id not in target_user_watched:
                    recommendations.add(movie_id)
                
                # Stop if we have enough recommendations
                if len(recommendations) >= top_n:
                    break
            if len(recommendations) >= top_n:
                break
                
        # 8. Fetch Movie Titles and average ratings for the recommended Movie IDs
        rec_movies = self.movies_df[self.movies_df['movieId'].isin(recommendations)]
        
        # Calculate average rating for these movies to display in UI
        avg_ratings = self.ratings_df.groupby('movieId')['rating'].mean().round(1).reset_index()
        avg_ratings.rename(columns={'rating': 'avg_rating'}, inplace=True)
        
        # Merge to get final result
        final_recs = pd.merge(rec_movies, avg_ratings, on='movieId', how='left')
        
        return final_recs[['title', 'avg_rating', 'genres']].head(top_n)