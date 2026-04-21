#!/usr/bin/env python3
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import sys
import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from vector_store.file_processor import VectorStoreManager
from langchain_huggingface import HuggingFaceEmbeddings

KB_NAME = "customer_service"

DOCUMENTS = {
    "faq_001.txt": """常见问题解答

Q: 如何查询订单状态？
A: 您可以登录我们的官方网站或APP，在"我的订单"页面查看订单状态。

Q: 如何申请退款？
A: 在订单详情页点击"申请退款"按钮，按照提示填写退款原因并提交。

Q: 退款需要多长时间到账？
A: 一般情况下，退款会在3-7个工作日内原路返回您的支付账户。

Q: 如何修改收货地址？
A: 在订单发货前，您可以在订单详情页修改收货地址。

Q: 商品质量有问题怎么办？
A: 请在收到商品后7天内联系客服，提供相关照片证明，我们将为您处理退换货。""",

    "faq_002.txt": """配送相关问题

Q: 支持哪些配送方式？
A: 我们支持顺丰、圆通、中通、韵达等多种配送方式。

Q: 配送时间需要多久？
A: 一般地区2-5天送达，偏远地区3-7天。

Q: 是否支持加急配送？
A: 部分地区支持加急配送，请在下单时选择相应选项。

Q: 如何查询物流信息？
A: 订单发货后，您可以在订单详情页查看物流单号和追踪信息。

Q: 配送过程中商品损坏怎么办？
A: 请在签收时拍照留存证据，并联系客服处理。""",

    "product_info.txt": """智能手环产品介绍

产品名称：智能健康手环 Pro

主要功能：
1. 心率监测 - 实时监测您的心率变化
2. 睡眠分析 - 分析您的睡眠质量
3. 运动追踪 - 支持跑步、骑行、游泳等多种运动模式
4. 消息提醒 - 接收手机通知提醒
5. 久坐提醒 - 定时提醒您活动身体

技术参数：
- 屏幕尺寸：1.4英寸 AMOLED
- 电池容量：200mAh
- 续航时间：约10天
- 防水等级：IP68
- 连接方式：蓝牙5.0

适用人群：
- 健身爱好者
- 关注健康的上班族
- 需要日常活动追踪的用户

注意事项：
- 首次使用请充满电
- 避免在高温环境下使用
- 定期清洁表带保持卫生""",

    "policy.txt": """售后服务政策

退换货政策：
1. 收到商品7天内，如商品完好无损，可申请无理由退换货
2. 收到商品15天内，如商品存在质量问题，可申请退换货
3. 定制商品不支持无理由退换货

保修政策：
1. 智能设备提供1年质保
2. 配件提供3个月质保
3. 人为损坏不在保修范围内

维修流程：
1. 联系客服说明问题
2. 客服指导检测或寄送维修
3. 维修完成后寄回给您

客服工作时间：
- 周一至周五：9:00 - 21:00
- 周六至周日：10:00 - 18:00
- 节假日：10:00 - 18:00"""
}

def load_config(config_path: str = "./config.yaml") -> dict:
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    print(f"=== 创建知识库: {KB_NAME} ===")
    
    config = load_config()
    milvus_config = config.get("milvus", {})
    embeddings_config = config.get("embeddings", {})
    file_processing_config = config.get("file_processing", {})
    
    milvus_host = milvus_config.get("host", "192.168.1.25")
    milvus_port = milvus_config.get("port", 19530)
    model_name = embeddings_config.get("model_name", "shibing624/text2vec-base-chinese")
    model_kwargs = embeddings_config.get("model_kwargs", {"device": "cpu"})
    encode_kwargs = embeddings_config.get("encode_kwargs", {"normalize_embeddings": True})
    chunk_size = file_processing_config.get("chunk_size", 500)
    chunk_overlap = file_processing_config.get("chunk_overlap", 50)
    
    print(f"配置参数:")
    print(f"  Milvus: {milvus_host}:{milvus_port}")
    print(f"  模型: {model_name}")
    print(f"  分块大小: {chunk_size} (重叠: {chunk_overlap})")
    
    kb_dir = f"./knowledge_bases/{KB_NAME}"
    docs_dir = os.path.join(kb_dir, "documents")
    os.makedirs(docs_dir, exist_ok=True)
    
    file_paths = []
    for filename, content in DOCUMENTS.items():
        file_path = os.path.join(docs_dir, filename)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        file_paths.append(file_path)
        print(f"✓ 写入文档: {filename}")
    
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs
    )
    print("✓ 加载 Embeddings 模型")
    
    vs_manager = VectorStoreManager(embedding=embeddings, collection_name=KB_NAME)
    vs_manager.connect(host=milvus_host, port=milvus_port)
    print(f"✓ 连接 Milvus: {milvus_host}:{milvus_port}")
    
    vs_manager.add_files(file_paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"✓ 成功添加 {len(file_paths)} 个文档")
    
    print(f"\n✅ 知识库 '{KB_NAME}' 创建完成！")

if __name__ == "__main__":
    main()