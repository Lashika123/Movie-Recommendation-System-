# Movie Recommendation System

## Overview
Exploratory analysis of movie ratings data and three simple recommenders, built in a Jupyter Notebook.

The data has 105,339 ratings from 668 users, with a catalogue of 10,329 movies.

## Recommenders
- **Popularity-based:** top-rated movies in a genre, with a minimum number of reviews
- **Content-based:** movies with similar genres, using TF-IDF and cosine similarity
- **User-based collaborative filtering:** movies liked by users with similar ratings, using cosine similarity

## Tools
Python, Pandas, Scikit-learn, ipywidgets

## How to run
1. Install the packages: `pip install pandas scikit-learn ipywidgets notebook`
2. Put `Movies.csv` and `Ratings.csv` in the project folder (they are not included in this repository).
3. Run `Movie Recommendation System.ipynb`.

## Limitations
The notebook does not yet measure recommendation accuracy.
