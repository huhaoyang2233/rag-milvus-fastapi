import os
import sys
import uvicorn
from dotenv import load_dotenv

load_dotenv()

os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from api.main import app

def main():
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    
    print(f"Starting RAG Query Service on {host}:{port}")
    print(f"Using HuggingFace endpoint: {os.environ.get('HF_ENDPOINT')}")
    uvicorn.run(app, host=host, port=port, reload=False)

if __name__ == "__main__":
    main()