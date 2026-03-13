import faiss
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from unidecode import unidecode
from rapidfuzz import process, fuzz

app = Flask(__name__)
CORS(app)


def normalize(text):
    return unidecode(str(text).lower().strip())


def expand_query(q):

    if "maymai" in q:
        q = q.replace("maymai", "may mai")

    return q


print("Loading model...")
model = SentenceTransformer("intfloat/multilingual-e5-base")

print("Loading index...")
index = faiss.read_index("faiss.index")

print("Loading products...")
df = pd.read_pickle("products.pkl")

df["name_norm"] = (df["product_vi"] + " " + df["product_en"]).apply(normalize)

names = df["name_norm"].tolist()


@app.route("/search")

def search():

    query = request.args.get("q", "")

    q = normalize(query)

    q = expand_query(q)


    # SKU search
    sku = df[df["product_code"].str.lower() == q]

    if len(sku) > 0:

        results = []

        for _, row in sku.iterrows():
            results.append({
                "code": row["product_code"],
                "name": row["product_vi"]
            })

        return jsonify(results)


    # keyword search
    keyword = df[df["name_norm"].str.contains(q, na=False)]

    if len(keyword) > 0:

        results = []

        for _, row in keyword.head(10).iterrows():

            results.append({
                "code": row["product_code"],
                "name": row["product_vi"]
            })

        return jsonify(results)


    # fuzzy
    best = process.extractOne(q, names, scorer=fuzz.partial_ratio)

    if best and best[1] > 70:

        corrected = best[0]

        fuzzy = df[df["name_norm"].str.contains(corrected.split()[0])]

        results = []

        for _, row in fuzzy.head(10).iterrows():

            results.append({
                "code": row["product_code"],
                "name": row["product_vi"]
            })

        return jsonify(results)


    # vector search
    query_text = "query: " + q

    vec = model.encode(
        [query_text],
        normalize_embeddings=True
    ).astype("float32")

    scores, ids = index.search(vec, 10)

    results = []

    for i in range(len(ids[0])):

        idx = ids[0][i]

        if idx == -1:
            continue

        row = df.iloc[idx]

        results.append({
            "code": row["product_code"],
            "name": row["product_vi"]
        })

    return jsonify(results)


app.run(host="0.0.0.0", port=5000)