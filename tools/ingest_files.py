#!/usr/bin/env python3
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sys
import argparse
import yaml

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_store import VectorStoreManager
from langchain_huggingface import HuggingFaceEmbeddings

def load_config(config_path: str = "./config.yaml") -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description="导入文件到 Milvus 向量库")
    parser.add_argument("files", nargs="+", help="要导入的文件路径")
    parser.add_argument("--host", help="Milvus 主机地址")
    parser.add_argument("--port", type=int, help="Milvus 端口")
    parser.add_argument("--collection", help="集合名称")
    parser.add_argument("--chunk_size", type=int, help="分块大小")
    parser.add_argument("--chunk_overlap", type=int, help="分块重叠")
    args = parser.parse_args()

    config = load_config()
    
    host = args.host or config.get("milvus", {}).get("host", "192.168.1.25")
    port = args.port or config.get("milvus", {}).get("port", 19530)
    collection = args.collection or config.get("milvus", {}).get("collection_name", "customer_service")
    chunk_size = args.chunk_size or config.get("file_processing", {}).get("chunk_size", 500)
    chunk_overlap = args.chunk_overlap or config.get("file_processing", {}).get("chunk_overlap", 50)
    model_name = config.get("embeddings", {}).get("model_name", "shibing624/text2vec-base-chinese")

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vs_manager = VectorStoreManager(embedding=embeddings, collection_name=collection)

    try:
        vs_manager.connect(host=host, port=port)
        print(f"✓ 连接 Milvus: {host}:{port}")

        vs_manager.add_files(file_paths=args.files, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        print(f"✓ 成功导入 {len(args.files)} 个文件到集合 '{collection}'")
    except Exception as e:
        print(f"✗ 错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()