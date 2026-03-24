import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import csr_matrix

# =========================
# LOAD DATA
# =========================

books = pd.read_csv("books.csv")
ratings = pd.read_csv("ratings.csv")
book_tags = pd.read_csv("book_tags.csv")
tags = pd.read_csv("tags.csv")

print("Books shape:", books.shape)
print("Ratings shape:", ratings.shape)

# =========================
# CONTENT BASED
# =========================

book_tags = book_tags.merge(tags, on="tag_id")

top_tags = (
    book_tags
    .sort_values("count", ascending=False)
    .groupby("goodreads_book_id")["tag_name"]
    .apply(lambda x: " ".join(x.head(5)))
    .reset_index()
)

books = books.merge(
    top_tags,
    left_on="book_id",
    right_on="goodreads_book_id",
    how="left"
)

books["tag_name"] = books["tag_name"].fillna("")
books = books.reset_index(drop=True)  # FIX 3: prevent index mismatch

books["combined_text"] = (
    books["title"] + " " +
    books["authors"] + " " +
    books["tag_name"]
)

# =========================
# TF-IDF MATRIX
# =========================

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf_matrix = tfidf.fit_transform(books["combined_text"])
print("TFIDF matrix shape:", tfidf_matrix.shape)

# =========================
# CONTENT RECOMMENDER
# =========================

def recommend_books_content(user_id, top_n=10):
    user_ratings = ratings[
        (ratings["user_id"] == user_id) &
        (ratings["rating"] >= 4)
    ]

    # FIX 1 & 2: use book_id and get positional indices
    book_positions = books[books["book_id"].isin(user_ratings["book_id"])].index.tolist()

    if len(book_positions) == 0:
        return "User has no high ratings"

    user_vector = np.asarray(np.mean(tfidf_matrix[book_positions], axis=0))
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()

    recommended_indices = [
        i for i in similarities.argsort()[::-1]
        if i not in book_positions
    ][:top_n]

    return books.iloc[recommended_indices][["title", "authors"]]

# =========================
# TEXT SEARCH RECOMMENDER
# =========================

def recommend_by_text(query, top_n=10):
    query_vector = tfidf.transform([query])
    similarities = cosine_similarity(query_vector, tfidf_matrix)
    similar_indices = similarities.flatten().argsort()[::-1][:top_n]
    return books.iloc[similar_indices][["title", "authors"]]

# =========================
# COLLABORATIVE FILTERING
# =========================

ratings = ratings.sort_values(by=["user_id"])
ratings["rating_order"] = ratings.groupby("user_id").cumcount()
ratings["max_order"] = ratings.groupby("user_id")["rating_order"].transform("max")

# FIX 5: avoid division by zero
ratings["recency_weight"] = ratings["rating_order"] / ratings["max_order"].replace(0, 1)

lambda_decay = 2
ratings["time_weight"] = np.exp(lambda_decay * ratings["recency_weight"])
ratings["weighted_rating"] = ratings["rating"] * ratings["time_weight"]

user_item_matrix = ratings.pivot_table(
    index="user_id",
    columns="book_id",
    values="weighted_rating",
    aggfunc="mean"
)

sparse_matrix = csr_matrix(user_item_matrix.fillna(0).values)

# =========================
# SVD MODEL
# =========================

svd = TruncatedSVD(n_components=50, random_state=42)
matrix_reduced = svd.fit_transform(sparse_matrix)
matrix_reconstructed = svd.inverse_transform(matrix_reduced)

predicted_ratings = pd.DataFrame(
    matrix_reconstructed,
    index=user_item_matrix.index,
    columns=user_item_matrix.columns
)

# =========================
# COLLABORATIVE RECOMMENDER
# =========================

def recommend_collaborative(user_id, top_n=10):
    if user_id not in predicted_ratings.index:
        return "User not found"

    user_scores = predicted_ratings.loc[user_id]
    rated_books = ratings[ratings["user_id"] == user_id]["book_id"]
    recommendations = user_scores.drop(rated_books, errors="ignore")
    top_books = recommendations.sort_values(ascending=False).head(top_n)

    return books[books["book_id"].isin(top_books.index)][["title", "authors"]]  # FIX 1

# =========================
# HYBRID RECOMMENDER
# =========================

scaler = MinMaxScaler()

def content_scores_for_user(user_id):
    user_ratings = ratings[
        (ratings["user_id"] == user_id) &
        (ratings["rating"] >= 4)
    ]

    book_positions = books[books["book_id"].isin(user_ratings["book_id"])].index.tolist()  # FIX 1

    if len(book_positions) == 0:
        return None

    user_vector = np.asarray(np.mean(tfidf_matrix[book_positions], axis=0))
    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()

    return pd.Series(similarities, index=books["book_id"])  # FIX 4

def recommend_hybrid(user_id, top_n=10, alpha=0.5):
    if user_id not in predicted_ratings.index:
        return "User not found"

    collab_scores = predicted_ratings.loc[user_id]
    content_scores = content_scores_for_user(user_id)

    if content_scores is None:
        return "User has no high ratings"

    hybrid_df = pd.DataFrame({
        "collab": collab_scores,
        "content": content_scores
    })

    hybrid_df[["collab", "content"]] = scaler.fit_transform(hybrid_df[["collab", "content"]])
    hybrid_df["final_score"] = alpha * hybrid_df["content"] + (1 - alpha) * hybrid_df["collab"]

    rated_books = ratings[ratings["user_id"] == user_id]["book_id"]
    hybrid_df = hybrid_df.drop(rated_books, errors="ignore")

    top_books = hybrid_df.sort_values("final_score", ascending=False).head(top_n)

    return books[books["book_id"].isin(top_books.index)][["title", "authors"]]  # FIX 1

# =========================
# RUN PROGRAM
# =========================

print("\n--- TEXT BASED RECOMMENDATION ---")
query = input("Enter genre / author / keyword: ")
print(recommend_by_text(query))

print("\n--- USER BASED RECOMMENDATION ---")
user_id = int(input("Enter user ID: "))
print(recommend_books_content(user_id))

print("\n--- COLLABORATIVE RECOMMENDATION ---")
print(recommend_collaborative(user_id))

print("\n--- HYBRID RECOMMENDATION ---")
print(recommend_hybrid(user_id))