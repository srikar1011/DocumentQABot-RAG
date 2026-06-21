import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client()

# Method 1: List of strings in contents
print("--- Method 1: List of strings ---")
try:
    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=["Apple", "Banana", "Orange"]
    )
    print(f"Method 1 length: {len(response.embeddings) if response.embeddings else 0}")
except Exception as e:
    print(f"Method 1 failed: {e}")

# Method 2: Call individually in a list comprehension (synchronous loop)
print("\n--- Method 2: Individual calls in loop ---")
try:
    results = []
    for text in ["Apple", "Banana", "Orange"]:
        resp = client.models.embed_content(
            model="gemini-embedding-2",
            contents=text
        )
        results.append(resp.embeddings[0].values)
    print(f"Method 2 success! Generated {len(results)} embeddings. Vector size: {len(results[0])}")
except Exception as e:
    print(f"Method 2 failed: {e}")

# Method 3: Using gemini-embedding-001
print("\n--- Method 3: gemini-embedding-001 list of strings ---")
try:
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=["Apple", "Banana", "Orange"]
    )
    print(f"Method 3 length: {len(response.embeddings) if response.embeddings else 0}")
except Exception as e:
    print(f"Method 3 failed: {e}")
