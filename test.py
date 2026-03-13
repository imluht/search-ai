import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from unidecode import unidecode
from rapidfuzz import process, fuzz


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

# normalize product name
df["name_norm"] = df["product_vi"].apply(normalize)

names = df["name_norm"].tolist()


while True:

    user_input = input("\nSearch: ")

    if user_input == "exit":
        break

    q = normalize(user_input)
    q = expand_query(q)

    # ================= SKU SEARCH =================

    sku = df[df["product_code"].str.lower() == q]

    if len(sku) > 0:

        print("\nSKU result:\n")

        for _, row in sku.iterrows():
            print(row["product_code"], "|", row["product_vi"])

        continue


    # ================= KEYWORD SEARCH =================

    keyword_results = df[df["name_norm"].str.contains(q, na=False)]

    if len(keyword_results) > 0:

        print("\nKeyword results:\n")

        for _, row in keyword_results.head(10).iterrows():
            print(row["product_code"], "|", row["product_vi"])

        continue


    # ================= FUZZY CORRECTION =================

    best_match = process.extractOne(
        q,
        names,
        scorer=fuzz.partial_ratio
    )

    if best_match and best_match[1] > 70:

        corrected = best_match[0]

        print(f"\nDid you mean: {corrected}\n")

        # tách từ
        words = corrected.split()

        # bỏ token chứa số (model hoặc sku)
        core_words = [w for w in words if not any(c.isdigit() for c in w)]

        mask = True

        for w in core_words:
            mask = mask & df["name_norm"].str.contains(w, na=False)

        fuzzy_results = df[mask]

        for _, row in fuzzy_results.head(10).iterrows():
            print(row["product_code"], "|", row["product_vi"])

        continue


    # ================= VECTOR SEARCH =================

    query_text = "query: " + q

    query_vector = model.encode(
        [query_text],
        normalize_embeddings=True
    ).astype("float32")

    scores, ids = index.search(query_vector, 20)

    print("\nVector results:\n")

    for i in range(len(ids[0])):

        idx = ids[0][i]
        score = scores[0][i]

        if idx == -1:
            continue

        row = df.iloc[idx]

        print(f"{i+1}. [{score:.3f}] {row['product_code']} | {row['product_vi']}")