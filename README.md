# Milvus-Serve: FastAPI RAG 服务

基于 FastAPI 和 Milvus 构建的高性能检索增强生成（RAG）服务，支持中文向量模型，开箱即用。

## ✨ 功能特点

- **高性能向量检索**：基于 Milvus 向量数据库，支持大规模数据存储和快速检索
- **中文支持**：内置中文向量模型，专为中文场景优化
- **多格式文档支持**：支持 PDF、TXT、DOCX 等多种文档格式
- **智能文档分块**：支持中文语义分块，保留上下文完整性
- **RESTful API**：提供简洁的 RESTful 接口，易于集成
- **配置化管理**：通过配置文件管理所有参数，灵活部署
- **国内镜像支持**：默认使用国内 HuggingFace 镜像，解决网络问题

## 🛠️ 技术栈

| 组件 | 技术 | 版本要求 |
|------|------|----------|
| 框架 | FastAPI | >= 0.100 |
| 向量数据库 | Milvus | >= 2.2 |
| 向量模型 | Sentence Transformers | >= 2.2 |
| 文档处理 | LangChain | >= 0.1 |
| 语言 | Python | >= 3.10 |

## 🚀 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 Milvus (使用 Docker)
docker run -d --name milvus -p 19530:19530 milvusdb/milvus:v2.2.11
```

### 2. 配置修改

编辑 `config.yaml` 文件：

```yaml
milvus:
  host: 192.168.1.25      # Milvus 主机地址
  port: 19530              # Milvus 端口
  collection_name: customer_service

embeddings:
  model_name: shibing624/text2vec-base-chinese  # 中文向量模型
  model_kwargs:
    device: cpu

api:
  host: 0.0.0.0
  port: 8000
  debug_mode: false

file_processing:
  chunk_size: 500        # 文档分块大小
  chunk_overlap: 50      # 分块重叠大小
```

### 3. 创建知识库

```bash
# 创建示例知识库（包含客服问答、产品信息等）
python create_kb.py

# 或导入自定义文档
python tools/ingest_files.py /path/to/your/documents/*.txt
```

### 4. 启动服务

```bash
python run_server.py
```

服务启动后访问：
- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

## 📡 API 接口

### 查询接口

```bash
POST /query
Content-Type: application/json

{
  "query": "如何申请退款？",
  "top_k": 4
}
```

**响应示例**：

```json
{
  "query": "如何申请退款？",
  "results": [
    {
      "content": "Q: 如何申请退款？\nA: 在订单详情页点击\"申请退款\"按钮...",
      "source": "./knowledge_bases/customer_service/documents/faq.txt",
      "score": 0.697
    }
  ]
}
```

### 健康检查

```bash
GET /health
```

**响应示例**：

```json
{
  "status": "healthy",
  "milvus_connection": "connected"
}
```

### 添加文件

```bash
POST /add_files
Content-Type: application/json

{
  "file_paths": ["/path/to/file1.pdf", "/path/to/file2.txt"],
  "chunk_size": 500,
  "chunk_overlap": 50
}
```

## 📁 项目结构

```
milvus_serve/
├── api/                    # FastAPI 接口模块
│   ├── __init__.py
│   └── main.py             # API 路由和业务逻辑
├── vector_store/           # 向量存储模块
│   ├── __init__.py
│   └── file_processor.py   # 文件处理和向量操作
├── tools/                  # 工具脚本
│   ├── __init__.py
│   └── ingest_files.py     # 文件导入工具
├── knowledge_bases/        # 知识库目录
│   └── customer_service/
│       └── documents/      # 文档存储
├── config.yaml             # 配置文件
├── create_kb.py            # 创建知识库脚本
├── run_server.py           # 服务启动脚本
└── requirements.txt        # 依赖列表
```

## 🧠 支持的向量模型

| 模型名称 | 语言 | 大小 | 说明 |
|----------|------|------|------|
| shibing624/text2vec-base-chinese | 中文 | ~400MB | 推荐用于中文场景 |
| all-MiniLM-L6-v2 | 英文 | ~100MB | 英文场景可用 |
| paraphrase-multilingual-MiniLM-L12-v2 | 多语言 | ~500MB | 多语言支持 |

## 🔧 自定义知识库

### 方式一：使用脚本创建

复制 `create_kb.py`，修改文档内容：

```python
KB_NAME = "my_knowledge_base"

DOCUMENTS = {
    "doc1.txt": "文档内容...",
    "doc2.txt": "更多内容..."
}
```

### 方式二：使用工具导入

```bash
python tools/ingest_files.py \
  ./docs/*.pdf \
  --collection my_knowledge_base \
  --host 192.168.1.25
```

## 📊 性能优化建议

1. **选择合适的分块大小**：
   - 长文档：chunk_size = 1000-2000
   - 短文档：chunk_size = 300-500

2. **调整检索参数**：
   - top_k 越小，响应越快
   - 建议值：3-10

3. **使用 GPU 加速**：
   ```yaml
   embeddings:
     model_kwargs:
       device: cuda
   ```

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

### 开发流程

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/your-feature`
3. 提交更改：`git commit -m 'Add some feature'`
4. 推送到分支：`git push origin feature/your-feature`
5. 创建 Pull Request

### 代码规范

- 使用 `black` 格式化代码
- 使用 `flake8` 检查代码风格
- 添加必要的单元测试

## 📄 许可证

本项目采用 MIT 许可证，详见 LICENSE 文件。

## 🙏 致谢

- [Milvus](https://milvus.io/) - 开源向量数据库
- [FastAPI](https://fastapi.tiangolo.com/) - 高性能 Python Web 框架
- [LangChain](https://www.langchain.com/) - LLM 应用开发框架
- [text2vec](https://github.com/shibing624/text2vec) - 中文文本向量化工具

---

**如果这个项目对你有帮助，请给个 ⭐️！**