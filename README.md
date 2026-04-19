# Movie Recommendation System

An end-to-end Machine Learning project built with Python, Pandas, and Streamlit. This project demonstrates how to build a recommendation engine using two distinct approaches: **Content-Based Filtering** and **Collaborative Filtering**.

## Features

* **Content-Based Filtering**: Suggests movies similar to a selected movie by utilizing the movie's genre metadata (One-Hot Encoding & Cosine Similarity).
* **Collaborative Filtering**: Suggests movies to a specific user by finding "similar users" based on historical movie ratings (User-Movie Matrix & Cosine Similarity).
* **Interactive UI**: A clean, beginner-friendly web application built with Streamlit.

## Tech Stack
* **Python**: Core programming language
* **Pandas**: Data manipulation, cleaning, and pivoting
* **Scikit-Learn**: Used purely for the `cosine_similarity` mathematical function
* **Streamlit**: For building the web application interface

## Project Structure
Movie_Recommender_Project/
├── data/                  # MovieLens datasets (movies.csv, ratings.csv)
├── models/                
│   └── recommender.py     # Core Pandas logic for CBF and CF
├── app.py                 # Streamlit User Interface
├── requirements.txt       # Dependencies
└── README.md              # Documentation
