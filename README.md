# Content-Based Movie Recommendation System Using a Two-Tower Neural Network

## Project Overview

This project builds a content-based movie recommendation system using the MovieLens dataset. The goal is to recommend movies to users based on their previous rating behaviour and the genre features of movies.

The project follows a Coursera-style recommendation approach where two separate neural networks are used:

1. A user neural network that learns a vector representation of each user’s preferences.
2. An item neural network that learns a vector representation of each movie’s features.

The two learned vectors are normalized and compared using a dot product to predict how much a user may like a movie.

This project also demonstrates two important stages in recommender systems:

1. Ranking: predicting ratings for movies and sorting them from highest to lowest.
2. Retrieval: using learned movie embeddings to find movies similar to a selected movie.

---

## Dataset

The project uses the MovieLens small dataset.


The main files used are:

[DATAset](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip)

* `movies.csv`
* `ratings.csv`

### `movies.csv`

This file contains movie information such as:

* `movieId`
* `title`
* `genres`

Example:

```text
movieId | title             | genres
1       | Toy Story (1995)   | Adventure|Animation|Children|Comedy|Fantasy
```

### `ratings.csv`

This file contains user rating information such as:

* `userId`
* `movieId`
* `rating`
* `timestamp`

Example:

```text
userId | movieId | rating | timestamp
1      | 1       | 4.0    | ...
```

---

## Project Objectives

The main objectives of this project are to:

* Build a content-based recommendation system.
* Create user preference features from movie ratings.
* Create item/movie features from movie genres.
* Train a two-tower neural network for rating prediction.
* Recommend top movies for a selected user.
* Use the trained item network to retrieve similar movies.
* Understand the difference between ranking and retrieval in recommender systems.

---

## Methodology

### 1. Data Loading

The dataset is loaded using Pandas.

```python
movies = pd.read_csv("ml-latest-small/movies.csv")
ratings = pd.read_csv("ml-latest-small/ratings.csv")
```

The `movies` dataset provides movie content information, while the `ratings` dataset provides user behaviour information.

---

### 2. Genre Encoding

The movie genres are originally stored as text, for example:

```text
Action|Adventure|Sci-Fi
```

Since machine learning models work with numbers, the genres are converted into separate numeric columns using one-hot encoding.

Example:

```text
Action | Adventure | Comedy | Drama | Sci-Fi
1      | 1         | 0      | 0     | 1
```

This allows the model to understand which genres belong to each movie.

---

### 3. Train/Test Split

The ratings data is split into training and testing sets.

```python
train_ratings, test_ratings = train_test_split(
    ratings,
    test_size=0.2,
    random_state=42
)
```

This is done before creating user profiles to reduce data leakage. The model learns from the training data and is evaluated on unseen test data.

---

### 4. Creating User Features

User features are created by calculating each user’s average rating for each genre.

For example, if a user usually gives high ratings to Action and Sci-Fi movies, their user profile may look like this:

```text
Action | Comedy | Drama | Romance | Sci-Fi
4.5    | 3.2    | 3.8   | 2.5     | 4.7
```

This represents the user’s taste across different movie genres.

---

### 5. Creating Item Features

Item features are created from the movie genre columns.

For example, a movie can be represented like this:

```text
Action | Comedy | Drama | Romance | Sci-Fi
1      | 0      | 1     | 0       | 0
```

This means the movie belongs to the Action and Drama genres.

---

### 6. Building the Training Data

The final training data is created by combining:

```text
user features + item features → actual rating
```

The final arrays are:

```python
X_user_train
X_item_train
y_train
```

Where:

* `X_user_train` contains user preference features.
* `X_item_train` contains movie genre features.
* `y_train` contains the actual rating given by the user.

---

## Model Architecture

The model follows a two-tower neural network structure.

### User Tower

The user tower receives user preference features and learns a user vector.

```text
user features → Dense layers → user vector
```

### Item Tower

The item tower receives movie genre features and learns a movie vector.

```text
movie features → Dense layers → movie vector
```

### Dot Product

The user vector and movie vector are normalized and compared using a dot product.

```text
normalized user vector · normalized movie vector → predicted rating
```

This means the model learns whether a user’s taste matches a movie’s features.

---

## Model Structure

The model uses:

* Dense layers
* ReLU activation
* Linear output vectors
* L2 normalization
* Dot product similarity
* Mean Squared Error loss
* Adam optimizer

The simplified model flow is:

```text
User Features ──→ user_NN ──→ User Vector ──┐
                                             ├── Dot Product → Predicted Rating
Movie Features ─→ item_NN ──→ Movie Vector ─┘
```

---

## Evaluation

The model is evaluated using:

* Mean Absolute Error
* Root Mean Squared Error

In the current notebook, the model achieved approximately:

```text
MAE  ≈ 0.70
RMSE ≈ 0.91
```

This means the model is wrong by about 0.7 rating points on average.

For a beginner-level content-based recommender using mainly genre features, this is a reasonable result.

---

## Ranking Step

The ranking step is used to recommend movies for a selected user.

The process is:

1. Select a user.
2. Repeat the user’s feature vector for all movies.
3. Pair the user with every movie.
4. Predict a rating for each movie.
5. Remove movies the user has already rated.
6. Sort the remaining movies by predicted rating.
7. Return the top recommended movies.

In simple terms:

```text
Ranking answers:
Which movies should be shown first to this user?
```

Example output:

```text
movieId | title | genres | predicted_rating
```

---

## Retrieval Step

The retrieval step uses the trained item neural network to find similar movies.

After the full model is trained, the item neural network is reused to create movie embeddings.

```text
movie features → item_NN → movie embedding vector
```

Movies with similar embedding vectors are considered similar.

This can be used to answer questions like:

```text
Find movies similar to Toy Story.
```

In simple terms:

```text
Retrieval answers:
Which movies are similar to this selected movie?
```

---

## Difference Between Ranking and Retrieval

| Step      | Meaning                                    | Output                |
| --------- | ------------------------------------------ | --------------------- |
| Ranking   | Predict ratings for a user and sort movies | Top movies for a user |
| Retrieval | Find movies with similar learned vectors   | Similar movies        |

Both are important in recommendation systems.

Ranking focuses on a specific user.

Retrieval focuses on finding similar items quickly.

---

## Results

The notebook produces two types of recommendation outputs:

### 1. Top Movie Recommendations for a User

This recommends movies that a selected user is likely to rate highly.

### 2. Similar Movie Retrieval

This finds movies similar to a selected movie using learned item embeddings.

For example, when searching for movies similar to an animated adventure movie, the model may return other movies with similar genre patterns and learned vector representations.

---

## Key Learning Points

This project helped me understand:

* How content-based recommendation works.
* How to create user features from rating history.
* How to create item features from movie genres.
* How a two-tower neural network works.
* How user and item embeddings are learned.
* How dot product can be used for rating prediction.
* The difference between retrieval and ranking.
* How to recommend top movies for a user.
* How to retrieve similar movies using learned item vectors.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* TensorFlow
* Keras
* MovieLens dataset
* Jupyter Notebook

---

## How to Run the Project

1. Clone this repository.

```bash
git clone https://github.com/tseunzy/Content-based_Recommender.git
```

2. Open the notebook.

```bash
jupyter notebook contentgpt_clean.ipynb
```

3. Install the required libraries if needed.

```bash
pip install pandas numpy scikit-learn tensorflow
```

4. Run the notebook cells from top to bottom.

---

## Project Structure

```text
.
├── contentbased_clean.ipynb
├── README.md
└── data/
    ├── movies.csv
    └── ratings.csv
```

---

## Conclusion

This project demonstrates a content-based movie recommendation system using a two-tower neural network. The model learns user and movie representations, predicts user ratings, recommends top movies for a selected user, and retrieves similar movies using learned item embeddings.

The project is a good beginner-friendly implementation of a neural network recommender system and provides a foundation for building more advanced recommendation systems in the future.
