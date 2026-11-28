import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embeddings(text_list, batch_size=16):
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = [t.strip() or " " for t in text_list[i:i + batch_size]]
        r = requests.post("http://localhost:11434/api/embed", json={
            "model": "bge-m3",
            "input": batch
        })
        data = r.json()
        if "embeddings" not in data:
            raise RuntimeError(f"Ollama error on batch {i}: {data}")
        all_embeddings.extend(data["embeddings"])
    return all_embeddings


jsons =os.listdir("jsons")
my_dicts =[]
chunk_id=0
for json_file in jsons:
    with open(f"jsons/{json_file}") as f:
        content = json.load(f)
    print(f"Creating embeddings for {json_file}")
    embeddings =create_embeddings([c['text'] for c in content['chunks']])
    for i, chunk in enumerate(content['chunks']):
        chunk['chunk_id']= chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id+=1
        my_dicts.append(chunk)
    
df = pd.DataFrame.from_records(my_dicts)
joblib.dump(df,'embeddings.joblib')


