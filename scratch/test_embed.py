import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

batch = ["This is a test document.", "Here is another test chunk."]
response = client.models.embed_content(
    model="gemini-embedding-2",
    contents=batch
)

print(f"Response type: {type(response)}")
print(f"Response: {response}")
print(f"Embeddings length: {len(response.embeddings) if hasattr(response, 'embeddings') else 'No embeddings attr'}")
if hasattr(response, 'embeddings'):
    for idx, emb in enumerate(response.embeddings):
        print(f"Embedding {idx} values type: {type(emb.values)}, length: {len(emb.values)}")
