import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import time
import requests
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def start_trainning(user_id: int, url: str):

    temp_filename_str = f"transactions_{time.time_ns()}.csv"
    with requests.get(url) as r:
        r.raise_for_status()
        with open(temp_filename_str, "wb") as f:
            f.write(r.content)
    
    logger.info("Downloaded transactions")
    # Load your 8 years of labeled data
    df: pd.DataFrame = pd.read_csv(temp_filename_str)
    logger.info("Loaded transactions")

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
    faiss.write_index(index, f"transactions_{user_id}.index")
    df.to_pickle(f"transactions_{user_id}.pkl")
    model.save(f"embedding_model/{user_id}")


if __name__ == "__main__":
    start_trainning(1)
