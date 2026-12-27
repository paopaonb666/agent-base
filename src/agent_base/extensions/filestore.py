"""上传附件存储（附件对话功能）：原始字节 + 解析文本双持久化。

设计要点：

- **原始字节入库**（BLOB/LONGBLOB）：与提取文本并存——未来可以换更好的
  解析器重新解析、可以扩展下载端点；chat-agent 把原始文件写磁盘却从不
  使用（路径字段是死数据），这里统一收进存储后端，零磁盘管理。
- **thread_id 发送时绑定**：上传发生在对话线程生成之前（新对话的首个
  附件），行先以空 thread_id 入库，invoke 引用时 ``bind_thread`` 回填；
  24 小时未绑定的孤儿行由 ``purge_orphans`` 机会式清理。
- **全部异步接口**：上传/invoke/删除都运行在事件循环里，mysql 用
  aiomysql 按操作连接，无需线程桥接。
- **存储后端跟随 checkpointer**（memory/mysql），与 toollog 同款装配
  语义；mysql 的建表 DDL 与 alembic 0003 迁移一致，未跑迁移的库也能自举。
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:  # pragma: no cover - import avoided at runtime
    from agent_base.core.config import Settings

logger = logging.getLogger(__name__)

# 未绑定线程的孤儿附件保留时长（小时），超过后在上传时机会式清理。
ORPHAN_MAX_AGE_HOURS = 24


def _utc_timestamp(value: datetime) -> float:
    """MySQL 会话时区固定 UTC：naive datetime 按 UTC 解释为 epoch 秒。"""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.timestamp()


_MYSQL_DDL = """
CREATE TABLE IF NOT EXISTS uploaded_files (
  file_id VARCHAR(32) PRIMARY KEY,
  thread_id VARCHAR(190) NOT NULL DEFAULT '',
  module VARCHAR(64) NOT NULL DEFAULT '',
  user_id VARCHAR(64) NOT NULL DEFAULT '',
  filename VARCHAR(255) NOT NULL,
  format VARCHAR(16) NOT NULL,
  pages INT NULL,
  paragraphs INT NULL,
  truncated SMALLINT NOT NULL DEFAULT 0,
  text_len INT NOT NULL DEFAULT 0,
  warning VARCHAR(500) NOT NULL DEFAULT '',
  extracted_text LONGTEXT,
  content LONGBLOB,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  INDEX idx_uf_thread (thread_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""


@dataclass(frozen=True)
class UploadedFileInfo:
    """一条上传附件：原始字节、解析文本与元信息。"""

    file_id: str
    filename: str
    format: str
    pages: int | None = None
    paragraphs: int | None = None
    truncated: bool = False
    text_len: int = 0
    extracted_text: str = ""
    content: bytes = b""
    warning: str = ""
    thread_id: str = ""
    module: str = ""
    # 上传者的记忆身份（X-User-Id；撤销文件时的属主判定依据）。
    # 旧库行缺省为空串：视为"无主遗留"，允许任意已验身份用户撤销。
    user_id: str = ""
    created_at: float = field(default_factory=time.time)

    def meta(self) -> dict[str, Any]:
        """对外元信息（不含提取文本与原始字节）。"""
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "format": self.format,
            "pages": self.pages,
            "text_len": self.text_len,
            "truncated": self.truncated,
            "user_id": self.user_id,
            **({"warning": self.warning} if self.warning else {}),
        }


@runtime_checkable
class UploadedFileStore(Protocol):
    """附件存储的最小接口；实现必须保证并发安全。"""

    async def save(self, info: UploadedFileInfo) -> None: ...

    async def get_many(
        self, file_ids: list[str], *, mode: str = "meta"
    ) -> list[UploadedFileInfo]: ...

    async def list_for_user(
        self, user_id: str, *, module: str | None = None, limit: int = 200
    ) -> list[UploadedFileInfo]: ...

    async def bind_thread(self, file_ids: list[str], thread_id: str) -> None: ...

    async def delete_for_thread(self, thread_id: str) -> None: ...

    async def delete_file(self, file_id: str) -> bool: ...

    async def purge_orphans(self, max_age_hours: int = ORPHAN_MAX_AGE_HOURS) -> int: ...


class MemoryUploadedFileStore:
    """进程内字典；memory 后端（重启即丢）与测试用。"""

    def __init__(self) -> None:
        self._files: dict[str, UploadedFileInfo] = {}

    async def save(self, info: UploadedFileInfo) -> None:
        self._files[info.file_id] = info

    async def get_many(self, file_ids: list[str], *, mode: str = "meta") -> list[UploadedFileInfo]:
        # 按 get_many 的请求顺序返回，注入顺序与前端附件列表一致。
        rank = {fid: idx for idx, fid in enumerate(file_ids)}
        found = sorted(
            (self._files[fid] for fid in file_ids if fid in self._files),
            key=lambda info: rank[info.file_id],
        )
        return found

    async def bind_thread(self, file_ids: list[str], thread_id: str) -> None:
        for fid in file_ids:
            info = self._files.get(fid)
            if info is None:
                continue
            if info.thread_id not in ("", thread_id):
                # 已被其他线程绑定（账本 流式-5）：不覆写——覆写会让"删新
                # 线程级联删掉仍被旧线程引用的文件"。
                continue
            self._files[fid] = replace(info, thread_id=thread_id)

    async def list_for_user(
        self, user_id: str, *, module: str | None = None, limit: int = 200
    ) -> list[UploadedFileInfo]:
        matched = [
            info
            for info in self._files.values()
            if info.user_id == user_id and (module is None or info.module == module)
        ]
        matched.sort(key=lambda info: info.created_at, reverse=True)
        return matched[: max(1, limit)]

    async def delete_for_thread(self, thread_id: str) -> None:
        self._files = {
            fid: info for fid, info in self._files.items() if info.thread_id != thread_id
        }

    async def delete_file(self, file_id: str) -> bool:
        return self._files.pop(file_id, None) is not None

    async def purge_orphans(self, max_age_hours: int = ORPHAN_MAX_AGE_HOURS) -> int:
        cutoff = time.time() - max_age_hours * 3600
        stale = [
            fid
            for fid, info in self._files.items()
            if not info.thread_id and info.created_at < cutoff
        ]
        for fid in stale:
            del self._files[fid]
        return len(stale)


class MysqlUploadedFileStore:
    """MySQL 附件表：共享连接池（WP2 条目 2）；无注入池时惰性自建。

    此前每次操作 ``aiomysql.connect`` 一次 TCP+握手（本机实测建连 p50
    1.83 ms vs 池取连接 0.095 ms）；改为从池取连接、操作完归还。
    """

    def __init__(self, settings: Settings, *, pool: Any = None) -> None:
        self._settings = settings
        self._pool: Any = pool
        self._owns_pool = pool is None
        self._table_ready = False

    async def _get_pool(self) -> Any:
        if self._pool is None:
            from agent_base.core.storage.mysql_pool import create_pool

            self._pool = await create_pool(self._settings, component="filestore")
            self._owns_pool = True
        return self._pool

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            yield conn

    async def aclose(self) -> None:
        """关闭自建池（注入的共享池由运行时统一关闭）。"""
        if self._pool is not None and self._owns_pool:
            from agent_base.core.storage.mysql_pool import close_pool

            await close_pool(self._pool)
            self._pool = None

    @staticmethod
    def _to_info(row: Any) -> UploadedFileInfo:
        created = row[13]
        return UploadedFileInfo(
            file_id=row[0],
            thread_id=row[1],
            module=row[2],
            user_id=row[3] or "",
            filename=row[4],
            format=row[5],
            pages=row[6],
            paragraphs=row[7],
            truncated=bool(row[8]),
            text_len=row[9],
            warning=row[10] or "",
            extracted_text=row[11] or "",
            content=bytes(row[12]) if row[12] is not None else b"",
            created_at=_utc_timestamp(created) if isinstance(created, datetime) else time.time(),
        )

    async def save(self, info: UploadedFileInfo) -> None:
        async with self._connection() as conn, conn.cursor() as cur:
            if not self._table_ready:
                await cur.execute(_MYSQL_DDL)
                self._table_ready = True
            await cur.execute(
                "INSERT INTO uploaded_files (file_id, thread_id, module, user_id,"
                " filename, format, pages, paragraphs, truncated, text_len, warning,"
                " extracted_text, content) VALUES (%s, %s, %s, %s, %s, %s, %s, %s,"
                " %s, %s, %s, %s, %s)",
                (
                    info.file_id,
                    info.thread_id,
                    info.module,
                    info.user_id,
                    info.filename,
                    info.format,
                    info.pages,
                    info.paragraphs,
                    int(info.truncated),
                    info.text_len,
                    info.warning,
                    info.extracted_text,
                    info.content,
                ),
            )

    _SELECT_META = (
        "SELECT file_id, thread_id, module, user_id, filename, format, pages, paragraphs,"
        " truncated, text_len, warning, created_at"
        " FROM uploaded_files"
    )
    _SELECT_TEXT = (
        "SELECT file_id, thread_id, module, user_id, filename, format, pages, paragraphs,"
        " truncated, text_len, warning, extracted_text, created_at"
        " FROM uploaded_files"
    )
    _SELECT_FULL = (
        "SELECT file_id, thread_id, module, user_id, filename, format, pages, paragraphs,"
        " truncated, text_len, warning, extracted_text, content, created_at"
        " FROM uploaded_files"
    )
    _SELECT = _SELECT_FULL

    @staticmethod
    def _to_info_meta(row: Any) -> UploadedFileInfo:
        created = row[11]
        return UploadedFileInfo(
            file_id=row[0],
            thread_id=row[1],
            module=row[2],
            user_id=row[3] or "",
            filename=row[4],
            format=row[5],
            pages=row[6],
            paragraphs=row[7],
            truncated=bool(row[8]),
            text_len=row[9],
            warning=row[10] or "",
            created_at=created.timestamp() if isinstance(created, datetime) else time.time(),
        )

    @staticmethod
    def _to_info_text(row: Any) -> UploadedFileInfo:
        created = row[12]
        return UploadedFileInfo(
            file_id=row[0],
            thread_id=row[1],
            module=row[2],
            user_id=row[3] or "",
            filename=row[4],
            format=row[5],
            pages=row[6],
            paragraphs=row[7],
            truncated=bool(row[8]),
            text_len=row[9],
            warning=row[10] or "",
            extracted_text=row[11] or "",
            created_at=created.timestamp() if isinstance(created, datetime) else time.time(),
        )

    async def get_many(self, file_ids: list[str], *, mode: str = "meta") -> list[UploadedFileInfo]:
        """按需取列（WP2 条目 16）：meta 不含正文/字节，text 含正文，full 全量。"""
        if mode not in ("meta", "text", "full"):
            raise ValueError(f"unknown filestore mode {mode!r}; expected meta/text/full")
        select, mapper = {
            "meta": (self._SELECT_META, self._to_info_meta),
            "text": (self._SELECT_TEXT, self._to_info_text),
            "full": (self._SELECT_FULL, self._to_info),
        }[mode]
        async with self._connection() as conn, conn.cursor() as cur:
            placeholders = ",".join("%s" for _ in file_ids)
            await cur.execute(f"{select} WHERE file_id IN ({placeholders})", file_ids)
            rows = await cur.fetchall()
        infos = {info.file_id: info for info in map(mapper, rows)}
        found = [infos[fid] for fid in file_ids if fid in infos]
        return found

    async def bind_thread(self, file_ids: list[str], thread_id: str) -> None:
        async with self._connection() as conn, conn.cursor() as cur:
            placeholders = ",".join("%s" for _ in file_ids)
            # 只绑定无主或本线程的文件（账本 S5/终审-4）：与 Memory
            # 后端同口径——已被其他线程绑定的不覆写。
            await cur.execute(
                f"UPDATE uploaded_files SET thread_id = %s WHERE file_id IN ({placeholders})"
                " AND (thread_id = '' OR thread_id = %s)",
                [thread_id, *file_ids, thread_id],
            )

    async def delete_for_thread(self, thread_id: str) -> None:
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute("DELETE FROM uploaded_files WHERE thread_id = %s", (thread_id,))

    async def purge_orphans(self, max_age_hours: int = ORPHAN_MAX_AGE_HOURS) -> int:
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM uploaded_files WHERE thread_id = '' AND created_at < %s",
                (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=max_age_hours),),
            )
            return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0

    async def delete_file(self, file_id: str) -> bool:
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute("DELETE FROM uploaded_files WHERE file_id = %s", (file_id,))
            return bool(cur.rowcount and cur.rowcount > 0)

    async def list_for_user(
        self, user_id: str, *, module: str | None = None, limit: int = 200
    ) -> list[UploadedFileInfo]:
        sql = f"{self._SELECT_META} WHERE user_id = %s"
        params: list[Any] = [user_id]
        if module is not None:
            sql += " AND module = %s"
            params.append(module)
        sql += " ORDER BY created_at DESC LIMIT %s"
        params.append(max(1, limit))
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(sql, tuple(params))
            return [self._to_info_meta(row) for row in await cur.fetchall()]


async def build_uploaded_file_store(
    settings: Settings, *, pool: Any = None
) -> UploadedFileStore | None:
    """按 settings 装配附件存储（跟随 checkpointer 后端；可注入共享池）。"""
    backend = settings.checkpointer.backend
    if backend == "memory":
        return MemoryUploadedFileStore()
    if backend == "mysql":
        return MysqlUploadedFileStore(settings, pool=pool)
    logger.warning("filestore: unknown checkpointer backend %r; attachments disabled", backend)
    return None


__all__ = [
    "MemoryUploadedFileStore",
    "MysqlUploadedFileStore",
    "UploadedFileInfo",
    "UploadedFileStore",
    "build_uploaded_file_store",
]
