import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from collections import Counter

# Load data
df = pd.read_pickle("transactions.pkl")
index = faiss.read_index("transactions.index")
model = SentenceTransformer("embedding_model")

def classify(text, k=5):
    # Encode the input text
    query_embedding = model.encode([text]).astype("float32")

    # Search k nearest neighbors
    distances, indices = index.search(query_embedding, k)

    # Retrieve categories of neighbors
    neighbor_categories = df.iloc[indices[0]]["category"].tolist()

    # Majority vote
    category_counts = Counter(neighbor_categories)
    predicted_category, count = category_counts.most_common(1)[0]

    # Compute confidence: inverse of average distance
    avg_distance = float(np.mean(distances[0]))
    confidence = max(0.0, 1 - avg_distance)  # normalize rough value
    confidence_level = round(confidence * 10, 1)

    return {
        "category": predicted_category,
        "confidence_level": confidence_level
    }


def test_classify():
    # Example
    text = "RECIBO Pepe Mobile, S.L.U. Nº RECIBO 0073 0100 755 CNFSHWZ REF. MANDATO PPHA017MEQ-000"
    print(classify(text))

    text = "Google pay: COMPRA EN Geni Coffee and More, CON LA TARJETA : 5489133148236506 EL 2025-11-15"
    print(classify(text))

    text = "RECIBO COMERCIALIZADORA REGULADA, GAS POWER, Nº RECIBO 0073 0100 755 CNHGPYM REF. MANDATO 1166569697"
    print(classify(text))

    text = "Google pay: COMPRA EN FORN LA TORNA SL, CON LA TARJETA : 5489133148236506 EL 2025-11-07"
    print(classify(text))

    text = "COMPRA EN UBER *TRIP, CON LA TARJETA : 5154520005341524 EL 2025-11-05"
    print(classify(text))

    text = "COMPRA EN NEPTUNO BASE 50, CON LA TARJETA : 5154520005341524 EL 2025-11-05"
    print(classify(text))
