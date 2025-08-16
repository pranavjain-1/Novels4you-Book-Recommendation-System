# Novels4you, Book Recommendation System 

# ----------------------------
# Setup & imports
# ----------------------------

import os  # standard library: used only for optional environment checks
import math  # standard library: occasional numeric helpers (not strictly required, but harmless)
import numpy as np  # numerical arrays used for FAISS and vector math
import pandas as pd  # tabular handling of the novels catalog

from sklearn.feature_extraction.text import TfidfVectorizer  # Scikit-learn TF-IDF for a simple recommender
from sklearn.metrics.pairwise import cosine_similarity  # Scikit-learn cosine similarity for TF-IDF vectors

# We will use Sentence-BERT via the sentence-transformers package (built on HuggingFace Transformers)
from sentence_transformers import SentenceTransformer  # high-level Sentence-BERT encoder from HuggingFace ecosystem

# FAISS for fast vector similarity search
try:
    import faiss  # Facebook AI Similarity Search library for nearest neighbor search
except ImportError:
    raise SystemExit(
        "FAISS is not installed. Please run:\n"
        "pip install faiss-cpu\n"
        "and also ensure sentence-transformers & scikit-learn are installed:\n"
        "pip install sentence-transformers scikit-learn pandas numpy"
    )  # provide a clear install hint if FAISS is missing

# ----------------------------
# Small example catalog (self-contained so the script works out-of-the-box)
# ----------------------------

# Create a small in-memory dataset of novels with titles, authors, genres, and short descriptions
novels = [  # a list of dictionaries—each entry is a novel
    {
        "title": "The Shadow of the Wind",  # book title
        "author": "Carlos Ruiz Zafón",  # author name
        "genre": "Mystery, Historical Fiction",  # simple genre tag
        "description": "A boy discovers a forgotten book in a secret library and is drawn into a mystery spanning decades in post-war Barcelona.",  # short synopsis used for text features
    },
    {
        "title": "Pride and Prejudice",
        "author": "Jane Austen",
        "genre": "Romance, Classic",
        "description": "A witty exploration of manners, marriage, and misunderstandings between Elizabeth Bennet and Mr. Darcy in Regency England.",
    },
    {
        "title": "Dune",
        "author": "Frank Herbert",
        "genre": "Science Fiction, Epic",
        "description": "On the desert planet Arrakis, political intrigue and prophecy collide as Paul Atreides faces destiny and survival.",
    },
    {
        "title": "The Name of the Rose",
        "author": "Umberto Eco",
        "genre": "Mystery, Historical Fiction, Philosophy",
        "description": "A medieval monastery becomes the scene of puzzling deaths as a friar and his novice investigate secrets and forbidden texts.",
    },
    {
        "title": "The Hobbit",
        "author": "J.R.R. Tolkien",
        "genre": "Fantasy, Adventure",
        "description": "Bilbo Baggins embarks on an unexpected journey with dwarves to reclaim a lost mountain home guarded by a dragon.",
    },
    {
        "title": "Rebecca",
        "author": "Daphne du Maurier",
        "genre": "Gothic, Mystery",
        "description": "A young bride arrives at the grand Manderley estate and finds herself haunted by the lingering presence of her husband's first wife.",
    },
    {
        "title": "The Road",
        "author": "Cormac McCarthy",
        "genre": "Post-apocalyptic, Literary",
        "description": "A father and son journey through a devastated landscape, clinging to hope and each other amid bleak survival.",
    },
    {
        "title": "The Secret History",
        "author": "Donna Tartt",
        "genre": "Literary Thriller",
        "description": "Elite college students in a Greek classics program fall into obsession and guilt after a deadly transgression.",
    },
    {
        "title": "The Three-Body Problem",
        "author": "Liu Cixin",
        "genre": "Science Fiction, Hard SF",
        "description": "A covert first contact with an alien civilization intertwines with a mysterious VR game and physics-defying phenomena.",
    },
    {
        "title": "Gone Girl",
        "author": "Gillian Flynn",
        "genre": "Thriller, Psychological",
        "description": "A marriage unravels when a wife goes missing, exposing unreliable narratives and razor-sharp mind games.",
    },
    {
        "title": "Circe",
        "author": "Madeline Miller",
        "genre": "Myth Retelling, Fantasy",
        "description": "The witch Circe tells her own story—power, exile, and transformation—in a lyrical reimagining of Greek myth.",
    },
    {
        "title": "The Night Circus",
        "author": "Erin Morgenstern",
        "genre": "Fantasy, Magical Realism",
        "description": "A mysterious circus appears without warning, setting the stage for a duel of magic and a star-crossed romance.",
    },
]  # end of the example dataset

# Convert the list of novels into a pandas DataFrame for convenient handling
df = pd.DataFrame(novels)  # DataFrame columns: title, author, genre, description

# ----------------------------
# Scikit-learn TF-IDF recommender (keyword-based)
# ----------------------------

# Build a TF-IDF vectorizer over the descriptions for a classic bag-of-words baseline
tfidf = TfidfVectorizer(stop_words="english")  # remove common English stopwords to reduce noise
tfidf_matrix = tfidf.fit_transform(df["description"])  # fit on descriptions and get sparse TF-IDF vectors (n_books x vocab)

# Define a function that uses TF-IDF + cosine similarity to suggest novels for a text query
def recommend_with_tfidf(query_text: str, top_k: int = 5):
    query_vec = tfidf.transform([query_text])  # transform the incoming query into the same TF-IDF space
    sims = cosine_similarity(query_vec, tfidf_matrix)[0]  # compute cosine similarity between query and all novels
    top_idx = np.argsort(-sims)[:top_k]  # get indices of the top_k most similar items (descending order)
    results = df.iloc[top_idx].copy()  # slice top results from the DataFrame
    results["score"] = sims[top_idx]  # attach similarity scores for transparency
    return results  # return a small DataFrame of matches

# ----------------------------
# Sentence-BERT + FAISS semantic search (vector similarity for descriptive queries)
# ----------------------------

# Load a compact Sentence-BERT model (HuggingFace Transformers under the hood) for semantic embeddings
sb_model_name = "sentence-transformers/all-MiniLM-L6-v2"  # 384-dim, fast and accurate for semantic search
sb_model = SentenceTransformer(sb_model_name)  # download/load the model weights

# Encode the corpus descriptions into dense vectors
corpus_embeddings = sb_model.encode(df["description"].tolist(), batch_size=32, show_progress_bar=False, convert_to_numpy=True)  # (n_books x dim)

# Normalize the embeddings to unit length—this makes inner product equivalent to cosine similarity
corpus_norms = np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)  # compute L2 norms per vector
corpus_embeddings = corpus_embeddings / np.clip(corpus_norms, 1e-12, None)  # divide by norms safely to avoid division by zero

# Build a FAISS index for fast nearest neighbor search using Inner Product (cosine if normalized)
dim = corpus_embeddings.shape[1]  # the embedding dimensionality (should be 384 for the chosen model)
index = faiss.IndexFlatIP(dim)  # a simple, exact index using inner product similarity
index.add(corpus_embeddings.astype(np.float32))  # add all corpus vectors to the FAISS index (float32 required)

# Define a semantic search function that uses Sentence-BERT + FAISS for descriptive queries
def recommend_with_semantic(query_text: str, top_k: int = 5):
    query_vec = sb_model.encode([query_text], convert_to_numpy=True)  # encode the free-form query to a dense vector
    query_vec = query_vec / np.clip(np.linalg.norm(query_vec, axis=1, keepdims=True), 1e-12, None)  # normalize to unit length
    scores, idx = index.search(query_vec.astype(np.float32), top_k)  # FAISS search returns (scores, indices)
    idx = idx[0]  # extract the indices array from FAISS output
    scores = scores[0]  # extract the similarity scores array
    results = df.iloc[idx].copy()  # fetch the top rows from the DataFrame
    results["score"] = scores  # attach FAISS inner-product scores (cosine due to normalization)
    return results  # return the semantic matches

# ----------------------------
# Unified helper: demonstrate both methods (consistent with description)
# ----------------------------

def recommend_novels(query_text: str, top_k: int = 5):
    tfidf_results = recommend_with_tfidf(query_text, top_k=top_k)  # keyword-oriented suggestions via Scikit-learn
    semantic_results = recommend_with_semantic(query_text, top_k=top_k)  # descriptive semantic search via Sentence-BERT + FAISS
    return tfidf_results, semantic_results  # return both result tables so the caller can compare

# ----------------------------
# Example usage (you can replace the query with any free-form description)
# ----------------------------

if __name__ == "__main__":  # make the demo runnable as a script
    query = "a tense psychological thriller about a missing person and marital secrets"  # sample descriptive query text
    print("\n=== TF-IDF (Scikit-learn) recommendations ===\n")  # label for TF-IDF output
    print(recommend_with_tfidf(query, top_k=5)[["title", "author", "genre", "score"]])  # show key columns for TF-IDF result

    print("\n=== Semantic (Sentence-BERT + FAISS) recommendations ===\n")  # label for semantic output
    print(recommend_with_semantic(query, top_k=5)[["title", "author", "genre", "score"]])  # show key columns for semantic result

    # You can also try a different style of query to see semantic search shine on descriptive requests
    alt_query = "an enchanting fantasy with a magical competition and a slow-burn romance"  # another example query
    print("\n=== Semantic results for an alternate query ===\n")  # label for second semantic test
    print(recommend_with_semantic(alt_query, top_k=5)[["title", "author", "genre", "score"]])  # display the second semantic run
