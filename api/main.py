from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import os
import sys
import traceback
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_store import VectorStoreManager

def load_config(config_path: str = "./config.yaml") -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

config = load_config()

app = FastAPI(title="RAG Query Service", version="1.0.0")

#解决跨域问题
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#请求体类
class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 4

class DocumentResponse(BaseModel):
    content: str
    source: Optional[str] = None
    score: Optional[float] = None

class QueryResponse(BaseModel):
    query: str
    results: List[DocumentResponse]

class AddFilesRequest(BaseModel):
    file_paths: List[str]
    chunk_size: Optional[int] = 500
    chunk_overlap: Optional[int] = 50

class AddFilesResponse(BaseModel):
    status: str
    message: str
    num_files: int

class CollectionInfo(BaseModel):
    collection_name: str
    status: str

class EmbeddingsConfig(BaseModel):
    model_name: str = "shibing624/text2vec-base-chinese"
    model_kwargs: Dict = {"device": "cpu"}
    encode_kwargs: Dict = {"normalize_embeddings": True}

class MilvusConfig(BaseModel):
    host: str = "192.168.1.25"
    port: int = 19530
    collection_name: str = "customer_service"

class Settings(BaseModel):
    milvus: MilvusConfig = MilvusConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    debug_mode: bool = False

class ErrorResponse(BaseModel):
    error: str
    detail: str
    traceback: Optional[str] = None

settings = Settings(
    milvus=MilvusConfig(
        host=config.get("milvus", {}).get("host", "192.168.1.25"),
        port=config.get("milvus", {}).get("port", 19530),
        collection_name=config.get("milvus", {}).get("collection_name", "customer_service")
    ),
    embeddings=EmbeddingsConfig(
        model_name=config.get("embeddings", {}).get("model_name", "shibing624/text2vec-base-chinese"),
        model_kwargs=config.get("embeddings", {}).get("model_kwargs", {"device": "cpu"}),
        encode_kwargs=config.get("embeddings", {}).get("encode_kwargs", {"normalize_embeddings": True})
    ),
    debug_mode=config.get("api", {}).get("debug_mode", False)
)
vector_store_manager: Optional[VectorStoreManager] = None
embeddings_model = None


def get_vector_store_manager() -> VectorStoreManager:
    global vector_store_manager
    if vector_store_manager is None:
        raise HTTPException(status_code=503, detail="Vector store not initialized")
    return vector_store_manager

#错误处理钩子
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    error_detail = str(exc)
    error_traceback = traceback.format_exc()
    
    print(f"Global exception handler caught: {error_detail}")
    print(f"Traceback: {error_traceback}")
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "detail": error_detail,
            "traceback": error_traceback if settings.debug_mode else None
        }
    )

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "detail": ""
        }
    )


@app.on_event("startup")
async def startup_event():
    global vector_store_manager, embeddings_model
    try:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        
        from langchain_huggingface import HuggingFaceEmbeddings
        
        embeddings_model = HuggingFaceEmbeddings(
            model_name=settings.embeddings.model_name,
            model_kwargs=settings.embeddings.model_kwargs,
            encode_kwargs=settings.embeddings.encode_kwargs
        )
        
        vector_store_manager = VectorStoreManager(
            embedding=embeddings_model,
            collection_name=settings.milvus.collection_name
        )
        vector_store_manager.connect(
            host=settings.milvus.host,
            port=settings.milvus.port
        )
        print(f"Successfully connected to Milvus at {settings.milvus.host}:{settings.milvus.port}")
    except Exception as e:
        print(f"Failed to initialize vector store: {e}")
        print(f"Traceback: {traceback.format_exc()}")

@app.on_event("shutdown")
async def shutdown_event():
    global vector_store_manager, embeddings_model
    print("Shutting down RAG Query Service...")
    vector_store_manager = None
    embeddings_model = None

@app.get("/health", response_model=Dict[str, str])
async def health_check():
    return {"status": "healthy"}

@app.get("/ready", response_model=Dict[str, str])
async def readiness_check():
    global vector_store_manager
    if vector_store_manager and vector_store_manager.vector_store:
        return {"status": "ready", "milvus_connection": "connected"}
    else:
        return {"status": "partial", "milvus_connection": "disconnected"}

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, vs_manager: VectorStoreManager = Depends(get_vector_store_manager)):
    results = vs_manager.similarity_search_with_score(request.query, k=request.top_k)
    formatted_results = []
    for doc, score in results:
        formatted_results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", ""),
            "score": float(score)
        })
    return QueryResponse(query=request.query, results=formatted_results)

@app.post("/add_files", response_model=AddFilesResponse)
async def add_files(request: AddFilesRequest, vs_manager: VectorStoreManager = Depends(get_vector_store_manager)):
    vs_manager.add_files(
        file_paths=request.file_paths,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap
    )
    return AddFilesResponse(
        status="success",
        message=f"Successfully added {len(request.file_paths)} files",
        num_files=len(request.file_paths)
    )

@app.get("/collection_info", response_model=CollectionInfo)
async def get_collection_info(vs_manager: VectorStoreManager = Depends(get_vector_store_manager)):
    return CollectionInfo(
        collection_name=vs_manager.collection_name,
        status="connected" if vs_manager.vector_store else "disconnected"
    )

@app.get("/settings", response_model=Settings)
async def get_settings():
    return settings

@app.put("/settings", response_model=Settings)
async def update_settings(new_settings: Settings):
    global settings, vector_store_manager
    settings = new_settings
    vector_store_manager = None
    return settings

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)