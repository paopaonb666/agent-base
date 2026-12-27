"""新增 outbox_events 与 task_idempotency 表（WP2 条目 23/24/140）。

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-27

说明
----
- ``outbox_events``：领域事件 outbox（WP3 relay 轮询未发布行发 RabbitMQ）。
- ``task_idempotency``：任务消费幂等表（worker 消费前 ``INSERT IGNORE`` 占位）。

两表与运行时 ``core/storage/ddl.py`` 的 ``_OUTBOX_EVENTS_MYSQL`` /
``_TASK_IDEMPOTENCY_MYSQL`` 保持同构；``IF NOT EXISTS`` 让全新库与已由
运行时自举建表的库都能幂等执行。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0012"
down_revision: str | Sequence[str] | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """升级 schema：创建 outbox_events 与 task_idempotency。"""
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS outbox_events (
              event_id VARCHAR(32) NOT NULL,
              event_type VARCHAR(64) NOT NULL,
              payload_json LONGTEXT NOT NULL,
              status VARCHAR(16) NOT NULL DEFAULT 'pending',
              attempts INT NOT NULL DEFAULT 0,
              created_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
              published_at TIMESTAMP(6) NULL,
              PRIMARY KEY (event_id),
              KEY idx_outbox_status (status, created_at)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS task_idempotency (
              task_id VARCHAR(128) NOT NULL,
              status VARCHAR(16) NOT NULL DEFAULT 'pending',
              result_ref VARCHAR(255) NOT NULL DEFAULT '',
              created_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
              updated_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
              PRIMARY KEY (task_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
    )


def downgrade() -> None:
    """降级 schema：删除两张中间件表。"""
    op.execute(sa.text("DROP TABLE IF EXISTS task_idempotency"))
    op.execute(sa.text("DROP TABLE IF EXISTS outbox_events"))
