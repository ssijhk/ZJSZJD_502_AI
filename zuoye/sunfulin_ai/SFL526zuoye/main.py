from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import os

from rag_service import RAGService

# 创建FastAPI应用
app = FastAPI(
    title="PDF RAG问答系统",
    description="基于PDF文档的检索增强生成问答系统",
    version="1.0.0"
)

# 初始化RAG服务
rag_service = RAGService(
    db_path="./chroma_data",
    collection_name="pdf_qa_collection"
)

# 自动加载uploads目录中的第一个PDF文件
available_pdfs = rag_service.get_available_pdfs()
if available_pdfs:
    first_pdf = available_pdfs[0]
    print(f"检测到uploads目录中有PDF文件，自动加载: {first_pdf}")
    load_result = rag_service.process_pdf_from_uploads(first_pdf)
    if load_result["success"]:
        print(f"自动加载成功: {load_result['message']}")
    else:
        print(f"自动加载失败: {load_result['message']}")
else:
    print("uploads目录中没有PDF文件，请上传PDF文件后使用")

# 配置静态文件和模板
templates_dir = os.path.join(os.path.dirname(__file__), "templates")


# 请求模型
class QueryRequest(BaseModel):
    question: str


# 响应模型
class QueryResponse(BaseModel):
    success: bool
    answer: Optional[str] = None
    message: Optional[str] = None
    sources: Optional[list] = None
    question: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """返回前端页面"""
    index_path = os.path.join(templates_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/upload/")
async def upload_pdf(file: UploadFile = File(...)):
    """
    上传并处理PDF文件

    Args:
        file: 上传的PDF文件

    Returns:
        处理结果
    """
    # 验证文件类型
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="只支持PDF文件格式")

    # 处理PDF文件
    result = await rag_service.process_pdf(file)

    if not result["success"]:
        raise HTTPException(status_code=500, detail=result["message"])

    return {
        "message": result["message"],
        "filename": result.get("filename"),
        "paragraphs_count": result.get("paragraphs_count")
    }


@app.post("/query/", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    """
    基于上传的PDF文档进行问答

    Args:
        request: 包含用户问题的请求对象

    Returns:
        问答结果
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="问题不能为空")

    result = rag_service.query(request.question)

    if not result["success"]:
        raise HTTPException(status_code=500, detail=result.get("message", "查询失败"))

    return QueryResponse(
        success=result["success"],
        answer=result["answer"],
        sources=result.get("sources", []),
        question=result.get("question")
    )


@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {"status": "healthy", "service": "PDF RAG System"}


@app.get("/available-pdfs/")
async def get_available_pdfs():
    """
    获取uploads目录中所有可用的PDF文件列表
    """
    pdfs = rag_service.get_available_pdfs()
    return {
        "success": True,
        "pdfs": pdfs,
        "current_file": rag_service.current_file
    }


@app.post("/load-pdf/{filename}")
async def load_pdf_from_uploads(filename: str):
    """
    直接加载uploads目录中的指定PDF文件

    Args:
        filename: PDF文件名

    Returns:
        加载结果
    """
    result = rag_service.process_pdf_from_uploads(filename)

    if not result["success"]:
        raise HTTPException(status_code=400, detail=result["message"])

    return {
        "message": result["message"],
        "filename": result.get("filename"),
        "paragraphs_count": result.get("paragraphs_count")
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)