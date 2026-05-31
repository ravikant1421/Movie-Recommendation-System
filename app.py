import pickle
import requests
import streamlit as st

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# -------------------------------------------------
# Configuration
# -------------------------------------------------

TMDB_API_KEY = "eee8a649e55a6c759ee25e76071e8567"

# -------------------------------------------------
# Load Model Files
# -------------------------------------------------

movies_df = pickle.load(
    open("models/movies.pkl", "rb")
)

similarity_matrix = pickle.load(
    open("models/similarity.pkl", "rb")
)

# -------------------------------------------------
# Helper Functions
# -------------------------------------------------

def fetch_movie_poster(movie_id):
    """
    Fetch movie poster from TMDB.
    """

    try:
        url = (
            f"https://api.themoviedb.org/3/movie/"
            f"{movie_id}"
            f"?api_key={TMDB_API_KEY}"
            f"&language=en-US"
        )

        response = requests.get(url, timeout=10)

        if response.status_code != 200:
            return None

        data = response.json()

        poster_path = data.get("poster_path")

        if not poster_path:
            return None

        return (
            "https://image.tmdb.org/t/p/w500"
            + poster_path
        )

    except Exception:
        return None


def get_recommendations(movie_title):
    """
    Returns top 5 recommended movies.
    """

    movie_index = movies_df[
        movies_df["title"] == movie_title
    ].index[0]

    similarity_scores = list(
        enumerate(
            similarity_matrix[movie_index]
        )
    )

    similarity_scores = sorted(
        similarity_scores,
        reverse=True,
        key=lambda x: x[1]
    )

    recommended_movie_names = []
    recommended_movie_posters = []

    for movie in similarity_scores[1:6]:

        movie_id = movies_df.iloc[movie[0]].movie_id

        recommended_movie_names.append(
            movies_df.iloc[movie[0]].title
        )

        recommended_movie_posters.append(
            fetch_movie_poster(movie_id)
        )

    return (
        recommended_movie_names,
        recommended_movie_posters
    )

# -------------------------------------------------
# UI
# -------------------------------------------------

st.title("🎬 Movie Recommendation System")

st.markdown(
    "Select a movie and get 5 similar movie recommendations."
)

movie_list = movies_df["title"].values

selected_movie = st.selectbox(
    "Choose a Movie",
    movie_list
)

# -------------------------------------------------
# Recommendation Button
# -------------------------------------------------

if st.button("🚀 Recommend Movies"):

    with st.spinner("Finding the best recommendations for you..."):

        movie_names, movie_posters = get_recommendations(
            selected_movie
        )

    st.success("Recommendations Ready!")

    col1, col2, col3, col4, col5 = st.columns(5)

    columns = [col1, col2, col3, col4, col5]

    for i in range(5):

        with columns[i]:

            st.markdown(
                f"**{movie_names[i]}**"
            )

            if movie_posters[i]:
                st.image(
                    movie_posters[i],
                    use_container_width=True
                )
            else:
                st.warning(
                    "Poster not available"
                )