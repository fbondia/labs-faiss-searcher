# py/buscar.py
import sys
import faiss
import pickle
from sentence_transformers import SentenceTransformer

query = sys.argv[1]
#modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
modelo = SentenceTransformer("intfloat/e5-base-v2")

index = faiss.read_index("index.faiss")
with open("metadata.pkl", "rb") as f:
    metadata = pickle.load(f)

nomes = metadata["nomes"]
textos = metadata["textos"]

embedding = modelo.encode([query])
distancias, indices = index.search(embedding, k=10)

for i, idx in enumerate(indices[0]):
    print("="*60)
    print(f"{i+1}. {nomes[idx]} (distância: {distancias[0][i]:.4f})")
    
    linhas = textos[idx].splitlines()
    primeiras = "\n".join(linhas[:1])
    print(primeiras)
    

# python3 buscar.py "termo"