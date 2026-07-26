"""文档管理路由(管理员)。"""
import anyio.to_thread
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from src.api.deps import get_container, require_admin
from src.api.schemas import (
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
)
from src.models.errors import DomainError, ValidationError

router = APIRouter()


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(_=Depends(require_admin), container=Depends(get_container)):
    """获取已上传的文档列表（管理员）"""
    try:
        stats = await anyio.to_thread.run_sync(container.knowledge_service.list_documents)
        return DocumentListResponse(documents=[DocumentInfo(**item) for item in stats])
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...), _=Depends(require_admin), container=Depends(get_container)
):
    """上传文档并进行 embedding（管理员）"""
    try:
        filename = file.filename or ""
        container.knowledge_service.validate_filename(filename)

        content = await file.read()
        result = await anyio.to_thread.run_sync(
            container.knowledge_service.upload, filename, content
        )
        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=result.leaf_count,
            message=(
                f"成功上传并处理 {filename}，叶子分块 {result.leaf_count} 个，"
                f"父级分块 {result.parent_count} 个（存入 PostgreSQL）"
            ),
        )
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}")


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(
    filename: str, _=Depends(require_admin), container=Depends(get_container)
):
    """删除文档在 Milvus 中的向量（保留本地文件，管理员）"""
    try:
        deleted = await anyio.to_thread.run_sync(container.knowledge_service.delete, filename)
        return DocumentDeleteResponse(
            filename=filename,
            chunks_deleted=deleted,
            message=f"成功删除文档 {filename} 的向量数据（本地文件已保留）",
        )
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")
