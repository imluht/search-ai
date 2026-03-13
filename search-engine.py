import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from unidecode import unidecode
from rapidfuzz import process, fuzz


# ================= NORMALIZE =================

def normalize(text):
    return unidecode(str(text).lower().strip())


# ================= LOAD =================

print("Loading model...")
model = SentenceTransformer("intfloat/multilingual-e5-base")

print("Loading index...")
index = faiss.read_index("faiss.index")

print("Loading products...")
df = pd.read_pickle("products.pkl")

df["name_norm"] = df["product_vi"].apply(normalize)

names = df["name_norm"].tolist()


# ================= VOCAB =================

vocab = [
    "may","mai","khoan","bua","cat",
    "dewalt","bosch","stanley",
    "goc","ban","thang"
]


# ================= TYPO CORRECTION =================

def correct_query(q):

    words = q.split()
    fixed = []

    for w in words:

        match = process.extractOne(
            w,
            vocab,
            scorer=fuzz.ratio
        )

        if match and match[1] > 70:
            fixed.append(match[0])
        else:
            fixed.append(w)

    return " ".join(fixed)


# ================= KEYWORD SEARCH =================

def keyword_search(q):

    words = q.split()

    mask = True

    for w in words:
        mask = mask & df["name_norm"].str.contains(w, na=False)

    results = df[mask].copy()

    if len(results) == 0:
        return results

    results["score"] = results["name_norm"].apply(
        lambda x: sum(w in x for w in words)
    )

    results = results.sort_values("score", ascending=False)

    return results


# ================= VECTOR SEARCH =================

def vector_search(q):

    query_text = "query: " + q

    query_vector = model.encode(
        [query_text],
        normalize_embeddings=True
    ).astype("float32")

    scores, ids = index.search(query_vector, 10)

    results = []

    for i in range(len(ids[0])):

        idx = ids[0][i]
        score = scores[0][i]

        if idx == -1:
            continue

        if score < 0.6:
            continue

        row = df.iloc[idx]

        results.append((score, row))

    return results


# ================= SKU SEARCH =================

def sku_search(q):

    res = df[df["product_code"].str.lower() == q]

    return res


# ================= MAIN SEARCH =================

def search(q):

    q = normalize(q)

    # SKU search
    sku = sku_search(q)

    if len(sku) > 0:

        print("\nSKU result:\n")

        for _, r in sku.iterrows():
            print(r["product_code"], "-", r["product_vi"])

        return


    # typo correction
    corrected = correct_query(q)

    if corrected != q:
        print("\nDid you mean:", corrected)


    # keyword search
    kw = keyword_search(corrected)

    if len(kw) > 0:

        print("\nKeyword results:\n")

        for _, r in kw.head(10).iterrows():
            print(r["product_code"], "-", r["product_vi"])

        return


    # vector search fallback
    vec = vector_search(corrected)

    if len(vec) > 0:

        print("\nVector results:\n")

        for score, r in vec:
            print(f"[{score:.3f}] {r['product_code']} - {r['product_vi']}")

        return


    print("\nNo product found.")


# ================= LOOP =================

while True:

    q = input("\nSearch: ")

    if q == "exit":
        break

    search(q)