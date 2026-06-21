import os
from google import genai
from dotenv import load_dotenv

# Load env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
print(f"API Key present: {'Yes' if api_key else 'No'}")

client = genai.Client(api_key=api_key)

try:
    print("Fetching models list...")
    # List models
    response = client.models.list()
    
    # Filter for embedding models
    print("\n--- Available Embedding Models ---")
    for model in response:
        if "embed" in model.name or "embed" in model.supported_actions:
            print(f"Name: {model.name} | Supported Actions: {model.supported_actions}")
            
except Exception as e:
    print(f"Failed to query models: {e}")
