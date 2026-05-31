# 🎬 Movie Recommendation System

A Machine Learning based Movie Recommendation Web Application built using **Python**, **Scikit-Learn**, **Pandas**, and **Streamlit**.

The application recommends movies similar to the one selected by the user using **Content-Based Filtering** and displays movie posters fetched from the TMDB API.

---

# 🚀 Features

* Recommend Top 5 Similar Movies
* Content-Based Recommendation Engine
* TMDB Movie Posters Integration
* Interactive Streamlit Web Interface
* Fast Similarity Search using Cosine Similarity
* Clean and Beginner-Friendly Code Structure

---

# 📂 Project Structure

```text
movie-recommender/
│
├── app.py
├── train_model.py
│
├── data/
│   ├── movies.csv
│   └── credits.csv
│
├── models/
│   ├── movies.pkl
│   └── similarity.pkl
│
├── requirements.txt
└── README.md
```

---

# 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* NLTK
* Streamlit
* Requests API
* TMDB API

---

# 📊 How the Recommendation System Works

The system uses **Content-Based Filtering**.

For every movie, the following information is combined:

* Overview
* Genres
* Keywords
* Cast
* Director

Example:

```text
Avatar
Adventure Action Fantasy
JamesCameron
SamWorthington
```

These features are converted into text vectors using:

```python
CountVectorizer(max_features=5000)
```

Then similarity between movies is calculated using:

```python
cosine_similarity()
```

Movies with the highest similarity score are recommended.

---

# ⚙️ Dataset

Dataset used:

* TMDB 5000 Movies Dataset
* TMDB 5000 Credits Dataset

Files:

```text
movies.csv
credits.csv
```

---

# 🧠 Model Training

Run:

```bash
python train_model.py
```

This script:

1. Loads movie dataset
2. Cleans and preprocesses data
3. Creates movie tags
4. Applies stemming
5. Generates feature vectors
6. Computes cosine similarity matrix
7. Saves model artifacts

Output:

```text
models/movies.pkl
models/similarity.pkl
```

---

# ▶️ Running the Application

Start Streamlit server:

```bash
streamlit run app.py
```

Application will be available at:

```text
http://localhost:8501
```

---

# 🔑 TMDB API Configuration

Create an account at:

https://www.themoviedb.org/

Generate an API key and update:

```python
TMDB_API_KEY = "YOUR_API_KEY"
```

inside:

```python
app.py
```

---

# 📦 Installation

Clone repository:

```bash
git clone https://github.com/yourusername/movie-recommender.git
```

Move into project folder:

```bash
cd movie-recommender
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# requirements.txt

```text
streamlit
pandas
numpy
scikit-learn
nltk
requests
```

---

# 🎯 Future Improvements

* Hybrid Recommendation System
* Collaborative Filtering
* User Login System
* Movie Ratings Integration
* Watchlist Feature
* Movie Trailers
* Genre-Based Search
* AI-Powered Recommendation Explanations

---

# 📸 Application Workflow

1. User selects a movie.
2. System finds the movie index.
3. Similarity scores are calculated.
4. Top 5 most similar movies are selected.
5. Posters are fetched from TMDB.
6. Recommendations are displayed on the Streamlit UI.

---

# 📈 Machine Learning Concepts Used

* Natural Language Processing (NLP)
* Feature Engineering
* Text Vectorization
* Stemming
* Cosine Similarity
* Content-Based Filtering

---

# 👨‍💻 Author
Ravikant Varma
Software Developer | Machine Learning Enthusiast

Developed using Python, Machine Learning, and Streamlit.

Feel free to fork, improve, and contribute to the project.

---

# ⭐ If You Like This Project

Give it a star on GitHub and share it with others.
