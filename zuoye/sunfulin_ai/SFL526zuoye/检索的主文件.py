import os
import chromadb
from VectorDB import VectorDBConnector
from tools import qwen_ef, build_prompt, prompt_templates, load_llm, load_Dashcope_llm

# 1、创建向量数据库实例
vector_db = VectorDBConnector("./chroma_data03","my_kaoqin", embedding_fn=qwen_ef)

# 2. 用户输入问题进行查询
user_query = "国家天文台是什么"
search_results = vector_db.search(user_query,6)

# 3. 构建 Prompt
prompt = build_prompt(prompt_templates["tianwen"], context=search_results['documents'][0], query=user_query)
print("拼接后的提示词：",prompt)

# 4.交给大模型回答
# 1）、调用我们自己封装的大模型函数（通用）
result= load_llm(
    model_name="qwen-plus",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    prompt =[
            {"role": "user", "content": prompt}
        ]
)

# 2）、调用我们自己封装的千问的模型
# result= load_Dashcope_llm(
#     model_name="qwen-plus",
#     prompt = prompt
# )

print(f"最终的回答：{result}")