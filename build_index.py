import pandas as pd
import faiss
import numpy as np
import pymysql

from sentence_transformers import SentenceTransformer
from unidecode import unidecode


# =========================
# NORMALIZE
# =========================

def normalize(text):
    return unidecode(str(text).lower().strip())


# =========================
# LOAD MODEL
# =========================

print("Loading model...")

model = SentenceTransformer("intfloat/multilingual-e5-base")


# =========================
# CONNECT DATABASE
# =========================

print("Connecting database...")

conn = pymysql.connect(
    host="203.29.18.252",
    user="my_dev_tat",
    password="9th+RRzjjp4wSNyai!DfI",
    database="dev_tat_mart",
    charset="utf8mb4"
)


# =========================
# LOAD DATA
# =========================

query = """
SELECT
    product_id,
    product_code,
    product_vi,
    product_en,
    shortname_vi,
    meta_vi,
    search_words_vi
FROM products_search_AI
limit 5000
"""

print("Loading products...")

df = pd.read_sql(query, conn)

conn.close()

df = df.fillna("")

print("Total rows:", len(df))


# =========================
# MERGE ALL TEXT COLUMNS
# =========================

df["all_text"] = (
    df["product_vi"] + " " +
    df["product_en"] + " " +
    df["shortname_vi"] + " " +
    df["meta_vi"] + " " +
    df["search_words_vi"] + " " +
    df["product_code"]
)


# =========================
# NORMALIZE TEXT
# =========================

df["text_norm"] = df["all_text"].apply(normalize)


# =========================
# PREPARE EMBEDDING TEXT
# =========================

texts = ["passage: " + x for x in df["text_norm"]]


print("Creating embeddings...")


embeddings = model.encode(
    texts,
    batch_size=128,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")


dimension = embeddings.shape[1]


# =========================
# BUILD FAISS INDEX
# =========================

print("Building FAISS index...")

index = faiss.IndexHNSWFlat(dimension, 32)

index.hnsw.efConstruction = 200
index.hnsw.efSearch = 64

index.add(embeddings)


# =========================
# SAVE FILE
# =========================

print("Saving index...")

faiss.write_index(index, "faiss.index")

df.to_pickle("products.pkl")

print("Index built successfully.")