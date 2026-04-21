import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader as LangchainTextLoader, Docx2txtLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings
from langchain_community.vectorstores import Milvus
from typing import List, Dict, Optional, Any
from pydantic import BaseModel
from abc import ABC, abstractmethod
import numpy as np

class FileLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> List[Any]:
        pass

class PDFLoader(FileLoader):
    def load(self, file_path: str) -> List[Any]:
        loader = PyPDFLoader(file_path)
        return loader.load()

class TextLoader(FileLoader):
    def load(self, file_path: str) -> List[Any]:
        loader = LangchainTextLoader(file_path, encoding='utf-8')
        return loader.load()

class DocxLoader(FileLoader):
    def load(self, file_path: str) -> List[Any]:
        loader = Docx2txtLoader(file_path)
        return loader.load()

class UniversalLoader(FileLoader):
    def load(self, file_path: str) -> List[Any]:
        loader = UnstructuredFileLoader(file_path)
        return loader.load()

class FileProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", "、", " "]
        )
        self.loader_map = {
            '.pdf': PDFLoader(),
            '.txt': TextLoader(),
            '.docx': DocxLoader(),
        }

    def _get_loader(self, file_path: str) -> FileLoader:
        ext = os.path.splitext(file_path)[-1].lower()
        return self.loader_map.get(ext, UniversalLoader())

    def load_file(self, file_path: str) -> List[Any]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        loader = self._get_loader(file_path)
        return loader.load(file_path)

    def split_text(self, documents: List[Any]) -> List[Any]:
        return self.text_splitter.split_documents(documents)

    def process_file(self, file_path: str) -> List[Any]:
        documents = self.load_file(file_path)
        return self.split_text(documents)

    def process_files(self, file_paths: List[str]) -> List[Any]:
        all_chunks = []
        for file_path in file_paths:
            chunks = self.process_file(file_path)
            all_chunks.extend(chunks)
        return all_chunks

class VectorStoreManager:
    def __init__(self, embedding: Embeddings, collection_name: str = "default"):
        self.embedding = embedding
        self.collection_name = collection_name
        self.vector_store = None

    # 连接到Milvus数据库
    def connect(self, host: str = "localhost", port: int = 19530):
        self.vector_store = Milvus(
            embedding_function=self.embedding,
            connection_args={"host": host, "port": port},
            collection_name=self.collection_name,
            auto_id=True
        )

    # 添加文档到向量数据库
    def add_documents(self, documents: List[Any]):
        if self.vector_store is None:
            raise ValueError("Vector store not connected. Call connect() first.")
        self.vector_store.add_documents(documents)

    # 读取文件并分块
    def add_files(self, file_paths: List[str], chunk_size: int = 500, chunk_overlap: int = 50):
        processor = FileProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        documents = processor.process_files(file_paths)
        self.add_documents(documents)

    # 按相似度搜索
    def similarity_search(self, query: str, k: int = 4) -> List[Any]:
        if self.vector_store is None:
            raise ValueError("Vector store not connected. Call connect() first.")
        return self.vector_store.similarity_search(query, k=k)

    # 按相似度搜索并返回分数
    def similarity_search_with_score(self, query: str, k: int = 4) -> List[tuple]:
        if self.vector_store is None:
            raise ValueError("Vector store not connected. Call connect() first.")
        return self.vector_store.similarity_search_with_score(query, k=k)