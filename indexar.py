# indexar.py
import os
import sys
import faiss
import pickle
from sentence_transformers import SentenceTransformer

#modelo = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
modelo = SentenceTransformer("intfloat/e5-base-v2")

diretorio = sys.argv[1]

textos = []
nomes = []

for nome_arquivo in os.listdir(diretorio):
    if nome_arquivo.endswith(".txt"):
        caminho = os.path.join(diretorio, nome_arquivo)
        with open(caminho, "r", encoding="utf-8") as f:
            texto = f.read()
            textos.append(texto)
            nomes.append(nome_arquivo)

embeddings = modelo.encode(textos, convert_to_numpy=True)
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# Salva índice, nomes e textos associados
faiss.write_index(index, "index.faiss")
with open("metadata.pkl", "wb") as f:
    pickle.dump({"nomes": nomes, "textos": textos}, f)

#python3 indexar.py docs