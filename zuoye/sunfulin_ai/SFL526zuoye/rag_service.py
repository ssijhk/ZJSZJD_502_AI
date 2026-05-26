import os
import sys
from typing import List, Dict, Any
from fastapi import UploadFile

from VectorDB import VectorDBConnector
from tools import extract_text_from_pdf, qwen_ef, build_prompt, prompt_templates, load_Dashcope_llm02


class RAGService:
    """RAG核心业务封装类"""

    def __init__(self, db_path: str = "./chroma_data", collection_name: str = "pdf_collection"):
        """
        初始化RAG服务

        Args:
            db_path: Chroma数据库存储路径
            collection_name: 集合名称
        """
        self.db_path = db_path
        self.collection_name = collection_name
        self.vector_db = None
        self.current_file = None
        self.is_initialized = False
        self.upload_dir = os.path.join(os.path.dirname(__file__), "uploads")

    def get_available_pdfs(self) -> List[str]:
        """
        获取uploads目录中所有可用的PDF文件

        Returns:
            PDF文件名列表
        """
        if not os.path.exists(self.upload_dir):
            return []
        
        pdf_files = []
        for filename in os.listdir(self.upload_dir):
            if filename.endswith('.pdf'):
                pdf_files.append(filename)
        return pdf_files

    def initialize_db(self):
        """初始化向量数据库"""
        if not self.is_initialized:
            self.vector_db = VectorDBConnector(
                dbpath=self.db_path,
                collection_name=self.collection_name,
                embedding_fn=qwen_ef
            )
            self.is_initialized = True

    def process_pdf_from_uploads(self, filename: str) -> Dict[str, Any]:
        """
        直接处理uploads目录中的PDF文件

        Args:
            filename: uploads目录中的PDF文件名

        Returns:
            包含处理结果的字典
        """
        try:
            # 验证文件存在
            file_path = os.path.join(self.upload_dir, filename)
            if not os.path.exists(file_path):
                return {
                    "success": False,
                    "message": f"文件不存在: {filename}"
                }

            # 验证文件类型
            if not filename.endswith('.pdf'):
                return {
                    "success": False,
                    "message": "只支持PDF文件格式"
                }

            self.current_file = filename

            # 初始化向量数据库
            self.initialize_db()

            # 提取PDF文本（提取所有页面）
            paragraphs = extract_text_from_pdf(
                file_path,
                page_numbers=None,  # 提取所有页面
                min_line_length=10
            )

            if not paragraphs:
                return {
                    "success": False,
                    "message": "未能从PDF中提取到文本内容"
                }

            # 向量化存储文档
            self.vector_db.add_documents(paragraphs, "Qwen")

            return {
                "success": True,
                "message": f"成功处理文件: {filename}，共提取 {len(paragraphs)} 个段落",
                "paragraphs_count": len(paragraphs),
                "filename": filename
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"处理文件时出错: {str(e)}"
            }

    async def process_pdf(self, file: UploadFile) -> Dict[str, Any]:
        """
        处理PDF文件：提取文本、分段、向量化存储

        Args:
            file: 上传的PDF文件对象

        Returns:
            包含处理结果的字典
        """
        try:
            # 1. 保存上传的文件
            upload_dir = os.path.join(os.path.dirname(__file__), "uploads")
            os.makedirs(upload_dir, exist_ok=True)

            file_path = os.path.join(upload_dir, file.filename)
            with open(file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)

            self.current_file = file.filename

            # 2. 初始化向量数据库
            self.initialize_db()

            # 3. 提取PDF文本（提取所有页面）
            paragraphs = extract_text_from_pdf(
                file_path,
                page_numbers=None,  # 提取所有页面
                min_line_length=10
            )

            if not paragraphs:
                return {
                    "success": False,
                    "message": "未能从PDF中提取到文本内容"
                }

            # 4. 向量化存储文档
            self.vector_db.add_documents(paragraphs, "Qwen")

            return {
                "success": True,
                "message": f"成功处理文件: {file.filename}，共提取 {len(paragraphs)} 个段落",
                "paragraphs_count": len(paragraphs),
                "filename": file.filename
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"处理文件时出错: {str(e)}"
            }

    def query(self, question: str, top_n: int = 6) -> Dict[str, Any]:
        """
        基于用户问题进行RAG检索和回答

        Args:
            question: 用户问题
            top_n: 检索的相关文档数量

        Returns:
            包含答案和相关信息的字典
        """
        try:
            if not self.is_initialized or not self.current_file:
                return {
                    "success": False,
                    "message": "请先上传PDF文档"
                }

            # 1. 检索相关文档
            search_results = self.vector_db.search(question, top_n)

            # 2. 获取检索到的文档内容
            relevant_docs = search_results['documents'][0] if search_results['documents'] else []
            distances = search_results['distances'][0] if search_results['distances'] else []

            if not relevant_docs:
                return {
                    "success": True,
                    "answer": "抱歉，我没有在文档中找到相关信息来回答您的问题。",
                    "sources": [],
                    "question": question
                }

            # 3. 构建提示词
            prompt = build_prompt(
                prompt_templates["tianwen"],
                context=relevant_docs,
                query=question
            )

            # 4. 调用大模型生成回答
            answer = load_Dashcope_llm02(
                model_name="qwen-plus",
                api_key=os.getenv("DASHSCOPE_API_KEY"),
                prompt=prompt
            )

            return {
                "success": True,
                "answer": answer,
                "sources": [
                    {
                        "content": doc[:200] + "..." if len(doc) > 200 else doc,
                        "distance": round(dist, 4) if idx < len(distances) else None
                    }
                    for idx, (doc, dist) in enumerate(zip(relevant_docs, distances))
                ],
                "question": question,
                "relevant_paragraphs_count": len(relevant_docs)
            }

        except Exception as e:
            return {
                "success": False,
                "message": f"查询时出错: {str(e)}"
            }

    def reset(self):
        """重置服务状态"""
        self.current_file = None
        self.is_initialized = False
        self.vector_db = None
