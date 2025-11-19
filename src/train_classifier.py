import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Load your 8 years of labeled data
df = pd.read_csv("transactions_202511181610.csv")

model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# Generate embeddings
embeddings = model.encode(df["description"].tolist(), show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# Build FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(embeddings)

# Save everything
faiss.write_index(index, "transactions.index")
df.to_pickle("transactions.pkl")
model.save("embedding_model")
