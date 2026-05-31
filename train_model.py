"""
train_model.py

Builds the movie recommendation model and
saves the processed dataframe and similarity matrix.
"""

import ast
import pickle

import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------------------------
# Configuration
# -------------------------------------------------

MAX_FEATURES = 5000

vectorizer = CountVectorizer(
    max_features=MAX_FEATURES,
    stop_words="english"
)

stemmer = PorterStemmer()


# -------------------------------------------------
# Helper Functions
# -------------------------------------------------

def extract_names(text):
    """
    Extract names from genres and keywords columns.
    """
    names = []

    for item in ast.literal_eval(text):
        names.append(item["name"])

    return names


def extract_top_cast(text):
    """
    Extract first 3 cast members.
    """
    cast_members = []

    for idx, actor in enumerate(ast.literal_eval(text)):
        if idx < 3:
            cast_members.append(actor["name"])
        else:
            break

    return cast_members


def extract_director(text):
    """
    Extract director name from crew column.
    """
    directors = []

    for person in ast.literal_eval(text):
        if person["job"] == "Director":
            directors.append(person["name"])

    return directors


def stem_text(text):
    """
    Apply stemming to all words.
    """
    words = []

    for word in text.split():
        words.append(stemmer.stem(word))

    return " ".join(words)


# -------------------------------------------------
# Data Preprocessing
# -------------------------------------------------

def load_and_prepare_data():
    """-
    Load and preprocess movie dataset.
    """

    movies_df = pd.read_csv("data/movies.csv")
    credits_df = pd.read_csv("data/credits.csv")

    merged_df = movies_df.merge(
        credits_df,
        on="title"
    )

    selected_columns = [
        "movie_id",
        "title",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew"
    ]

    movies = merged_df[selected_columns]

    movies.dropna(inplace=True)

    # Convert JSON-like strings to lists
    movies["genres"] = movies["genres"].apply(extract_names)
    movies["keywords"] = movies["keywords"].apply(extract_names)
    movies["cast"] = movies["cast"].apply(extract_top_cast)
    movies["crew"] = movies["crew"].apply(extract_director)

    movies["overview"] = movies["overview"].apply(
        lambda x: x.split()
    )

    # Remove spaces from names
    columns_to_clean = [
        "genres",
        "keywords",
        "cast",
        "crew"
    ]

    for column in columns_to_clean:
        movies[column] = movies[column].apply(
            lambda items: [item.replace(" ", "") for item in items]
        )

    # Create tags column
    movies["tags"] = (
        movies["overview"]
        + movies["genres"]
        + movies["keywords"]
        + movies["cast"]
        + movies["crew"]
    )

    final_df = movies[["movie_id", "title", "tags"]]

    final_df["tags"] = final_df["tags"].apply(
        lambda x: " ".join(x).lower()
    )

    final_df["tags"] = final_df["tags"].apply(stem_text)

    return final_df


# -------------------------------------------------
# Model Training
# -------------------------------------------------

def build_similarity_matrix(movie_df):
    """
    Convert text tags into vectors and calculate similarity.
    """

    vectors = vectorizer.fit_transform(
        movie_df["tags"]
    ).toarray()

    similarity_matrix = cosine_similarity(vectors)

    return similarity_matrix


def save_model(movie_df, similarity_matrix):
    """
    Save model artifacts.
    """
    
    with open("models/movies.pkl", "wb") as file:
        pickle.dump(movie_df, file)

    with open("models/similarity.pkl", "wb") as file:
        pickle.dump(similarity_matrix, file)

    print("Model saved successfully.")


# -------------------------------------------------
# Main
# -------------------------------------------------

if __name__ == "__main__":

    print("Preparing dataset...")

    movie_df = load_and_prepare_data()

    print("Generating similarity matrix...")

    similarity_matrix = build_similarity_matrix(
        movie_df
    )

    save_model(
        movie_df,
        similarity_matrix
    )

    print("Training completed.")