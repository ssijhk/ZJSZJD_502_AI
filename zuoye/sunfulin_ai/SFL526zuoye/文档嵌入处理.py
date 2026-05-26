import math

from VectorDB import VectorDBConnector
from tools import extract_text_from_pdf,qwen_ef
# 一、文档加载和分割
paragraphs = extract_text_from_pdf("./data/sample.pdf", page_numbers=[3, 4], min_line_length=10)
print("===分块结果：===")
for i,p in enumerate(paragraphs):
    print(f"第{i+1}段：")
    print(f"{p}")
    print("="*50)

vectorDB = VectorDBConnector("./chroma_data03","my_kaoqin", embedding_fn=qwen_ef)

print("===开始向量化存储===")
# 3、存储文档。
# 由于千问的向量化模型，一次只能处理10个段落，所以需要分批处理。

vectorDB.add_documents(paragraphs,"Qwen")

print("===向量化存储完成===")