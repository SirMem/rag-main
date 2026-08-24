"""文档管理路由(管理员)。"""
import anyio.to_thread
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile

from src.api.deps import get_container, require_admin
from src.api.schemas import (
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentStatusResponse,
    DocumentUploadAccepted,
)
from src.models.errors import DomainError, NotFoundError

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


@router.post("/documents/upload", status_code=202, response_model=DocumentUploadAccepted)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    _=Depends(require_admin),
    container=Depends(get_container),
):
    """
    background_tasks
    UplaodFile
    Depend
    anyio
    """
    """上传文档:立即返回 202,摄取在后台按状态机推进（管理员）"""
    try:
        filename = file.filename or ""
        container.knowledge_service.validate_filename(filename)

        content = await file.read()
        record = await anyio.to_thread.run_sync(
            container.knowledge_service.begin_upload, filename, content
        )
        background_tasks.add_task(
            container.knowledge_service.process_document, record["id"], filename
        )
        return DocumentUploadAccepted(
            document_id=record["id"],
            filename=filename,
            version=record["version"],
            status=record["status"],
            message=f"已接收 {filename}，正在后台处理；可通过状态接口查询进度",
        )
    except (DomainError, HTTPException):
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}")


def _to_status_response(record: dict) -> DocumentStatusResponse:
    return DocumentStatusResponse(
        document_id=record["id"],
        filename=record["filename"],
        version=record["version"],
        status=record["status"],
        file_type=record["file_type"],
        failed_stage=record["failed_stage"],
        error_message=record["error_message"],
        parent_count=record["parent_count"],
        leaf_count=record["leaf_count"],
        created_at=record["created_at"],
        updated_at=record["updated_at"],
    )


@router.get("/documents/{filename}/status", response_model=DocumentStatusResponse)
async def document_status(
    filename: str, _=Depends(require_admin), container=Depends(get_container)
):
    """查询文档摄取状态（管理员）"""
    record = await anyio.to_thread.run_sync(
        container.knowledge_service.get_document_status, filename
    )
    if not record:
        raise NotFoundError(f"文档不存在: {filename}")
    return _to_status_response(record)


@router.post("/documents/{filename}/retry", status_code=202, response_model=DocumentUploadAccepted)
async def retry_document(
    filename: str,
    background_tasks: BackgroundTasks,
    _=Depends(require_admin),
    container=Depends(get_container),
):
    """重试失败文档:摄取失败重新后台摄取;清理失败恢复删除（管理员）"""
    record = await anyio.to_thread.run_sync(container.knowledge_service.retry, filename)
    if record["status"] == "deleted":
        return DocumentUploadAccepted(
            document_id=record["id"],
            filename=filename,
            version=record["version"],
            status="deleted",
            message=f"{filename} 清理完成，文档已删除",
        )
    background_tasks.add_task(
        container.knowledge_service.process_document, record["id"], filename
    )
    return DocumentUploadAccepted(
        document_id=record["id"],
        filename=filename,
        version=record["version"],
        status=record["status"],
        message=f"已重新调度 {filename} 的摄取",
    )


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
