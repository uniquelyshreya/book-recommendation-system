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

print("Books:", books.shape)
print("Ratings:", ratings.shape)

# Keep only ratings for books that exist
ratings = ratings[ratings["book_id"].isin(books["book_id"])]
# =========================
# DATASET ANALYSIS (FOR VIVA)
# =========================

print("\n" + "="*60)
print("DATASET ANALYSIS")
print("="*60)

total_users = ratings["user_id"].nunique()
total_ratings = len(ratings)
total_books = books["book_id"].nunique()

print("Total users in ratings dataset:", total_users)
print("Total ratings:", total_ratings)
print("Total books:", total_books)

# Ratings whose book_id is not present in books.csv
missing_books = ratings[~ratings["book_id"].isin(books["book_id"])]
missing_count = len(missing_books)

print("\nRatings with book_id not in books dataset:", missing_count)
print("Percentage of invalid ratings:", round((missing_count / total_ratings) * 100, 2), "%")

# Users whose rated books do not match books dataset
users_without_valid_books = (
    ratings.groupby("user_id")["book_id"]
    .apply(lambda x: not any(x.isin(books["book_id"])))
).sum()

print("\nUsers whose rated books were not usable for content model:", users_without_valid_books)

print("="*60)

# =========================
# CONTENT BASED PREP
# =========================

book_tags = book_tags.merge(tags, on="tag_id")

top_tags = (
    book_tags.sort_values("count", ascending=False)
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

books["combined_text"] = (
    books["title"] + " " +
    books["authors"] + " " +
    books["tag_name"]
)

books = books.reset_index(drop=True)

# Map book_id -> position
book_index = pd.Series(books.index, index=books["book_id"])

# =========================
# TF-IDF
# =========================

tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf_matrix = tfidf.fit_transform(books["combined_text"])

# =========================
# CONTENT RECOMMENDER
# =========================

def recommend_content(user_id, top_n=5):

    user_ratings = ratings[ratings["user_id"] == user_id]

    if user_ratings.empty:
        return books.sort_values("average_rating", ascending=False).head(top_n)[["title","authors"]]

    valid_books = user_ratings["book_id"].isin(book_index.index)
    book_positions = book_index[user_ratings.loc[valid_books, "book_id"]].values

    if len(book_positions) == 0:
        return books.sort_values("average_rating", ascending=False).head(top_n)[["title","authors"]]

    user_vector = np.asarray(tfidf_matrix[book_positions].mean(axis=0))

    similarities = cosine_similarity(user_vector, tfidf_matrix).flatten()

    rated_books = set(user_ratings["book_id"])

    indices = np.argsort(similarities)[::-1]

    recs = []
    for i in indices:
        if books.iloc[i]["book_id"] not in rated_books:
            recs.append(i)
        if len(recs) == top_n:
            break

    return books.iloc[recs][["title","authors"]]

# =========================
# COLLABORATIVE FILTERING
# =========================

ratings = ratings.sort_values(by=["user_id"])

ratings["rating_order"] = ratings.groupby("user_id").cumcount()
ratings["max_order"] = ratings.groupby("user_id")["rating_order"].transform("max")

ratings["recency_weight"] = ratings["rating_order"] / ratings["max_order"].replace(0,1)
ratings["weighted_rating"] = ratings["rating"] * np.exp(2 * ratings["recency_weight"])

user_item = ratings.pivot_table(
    index="user_id",
    columns="book_id",
    values="weighted_rating"
)

sparse = csr_matrix(user_item.fillna(0).values)

print("Training SVD...")

svd = TruncatedSVD(n_components=50, random_state=42)
reduced = svd.fit_transform(sparse)
reconstructed = svd.inverse_transform(reduced)

predicted = pd.DataFrame(
    reconstructed,
    index=user_item.index,
    columns=user_item.columns
)

# =========================
# COLLAB RECOMMENDER
# =========================

def recommend_collab(user_id, top_n=5):

    if user_id not in predicted.index:
        return books.sort_values("average_rating", ascending=False).head(top_n)[["title","authors"]]

    scores = predicted.loc[user_id]
    rated = ratings[ratings["user_id"] == user_id]["book_id"]

    recs = scores.drop(rated, errors="ignore").sort_values(ascending=False).head(top_n)

    return books[books["book_id"].isin(recs.index)][["title","authors"]]

# =========================
# HYBRID
# =========================

scaler = MinMaxScaler()

def content_scores(user_id):

    user_ratings = ratings[ratings["user_id"] == user_id]

    valid_books = user_ratings["book_id"].isin(book_index.index)
    book_positions = book_index[user_ratings.loc[valid_books, "book_id"]].values

    if len(book_positions) == 0:
        return None

    user_vector = np.asarray(tfidf_matrix[book_positions].mean(axis=0))
    sim = cosine_similarity(user_vector, tfidf_matrix).flatten()

    return pd.Series(sim, index=books["book_id"])

def recommend_hybrid(user_id, top_n=5):

    if user_id not in predicted.index:
        return books.sort_values("average_rating", ascending=False).head(top_n)[["title","authors"]]

    collab = predicted.loc[user_id]
    content = content_scores(user_id)

    if content is None:
        return recommend_collab(user_id)

    df = pd.concat([collab, content], axis=1)
    df.columns = ["collab", "content"]
    df = df.fillna(0)

    df[["collab","content"]] = scaler.fit_transform(df[["collab","content"]])

    df["score"] = 0.5 * df["collab"] + 0.5 * df["content"]

    rated = ratings[ratings["user_id"] == user_id]["book_id"]
    df = df.drop(rated, errors="ignore")

    top = df.sort_values("score", ascending=False).head(top_n)

    return books[books["book_id"].isin(top.index)][["title","authors"]]

# =========================
# TEXT SEARCH
# =========================

def recommend_text(query, top_n=5):
    query_vector = tfidf.transform([query])
    similarities = cosine_similarity(query_vector, tfidf_matrix)
    indices = similarities.flatten().argsort()[::-1][:top_n]
    return books.iloc[indices][["title","authors"]]

# =========================
# PRINT FUNCTION
# =========================

def print_section(title, df):
    print("\n" + "="*60)
    print(title)
    print("="*60)

    if df is None or len(df) == 0:
        print("No recommendations found")
        return

    for i, (_, row) in enumerate(df.iterrows(), 1):
        print(f"{i}. {row['title']} | {row['authors']}")

# =========================
# MENU
# =========================

def main():
    while True:
        print("\n" + "="*40)
        print("BOOK RECOMMENDER SYSTEM")
        print("="*40)
        print("1. Search by text")
        print("2. Recommend by user ID")
        print("3. Exit")

        choice = input("Enter choice: ")

        if choice == "1":
            query = input("Enter keyword: ")
            print_section("TEXT RESULTS", recommend_text(query))

        elif choice == "2":
            try:
                user_id = int(input("Enter user ID: "))
            except:
                print("Invalid input")
                continue

            print_section("CONTENT BASED", recommend_content(user_id))
            print_section("COLLABORATIVE", recommend_collab(user_id))
            print_section("HYBRID", recommend_hybrid(user_id))

        elif choice == "3":
            break

        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()