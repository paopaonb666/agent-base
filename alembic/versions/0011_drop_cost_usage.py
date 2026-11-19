"""移除遗留的 cost_usage 成本账本表（成本治理模块整体下线）。

Revision ID: 0011
Revises: 0010
Create Date: 2026-11-19

说明
----
``cost_usage`` 从未由本迁移链创建：它由成本治理模块（LLM 用量计量 +
日/月预算熔断）在运行时按幂等 DDL 自举——sqlite 为跟随 checkpointer 库
文件的独立账本连接，mysql 跟随 checkpointer 的 MySQL 库。该模块已因与
长任务（ADR-014 miner 管线）的结构性冲突整体下线（见 CHANGELOG
Unreleased 的 Removed 节），代码侧不再建表、不再读写；本迁移负责清理
MySQL 部署遗留的孤儿表。

- sqlite 后端无 alembic：checkpointer 库文件里如有遗留表，随库文件留存
  （零代码引用，无害）；确需清理可手工 ``DROP TABLE cost_usage``。
- Redis 侧的 ``cost:day:*`` / ``cost:month:*`` 计数键自带 TTL（40/400 天），
  自动过期，无需清理动作。

DROP 用 ``IF EXISTS``：全新库（表从未建出）上执行同样安全——迁移必须与
"表可能存在也可能不存在"两种现状幂等共存（同 0010 的幂等共存放则）。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """升级 schema：删除遗留的成本账本表（IF EXISTS 幂等）。"""
    op.execute(sa.text("DROP TABLE IF EXISTS `cost_usage`"))


def downgrade() -> None:
    """降级 schema：按历史 DDL 重建 cost_usage（仅为回滚对齐 schema）。

    历史口径：模块运行时本就按幂等 DDL 自举建表，downgrade 后即便回到
    带成本治理的旧版本，惰性建表也会在首次写入前重建；这里显式重建只为
    让 schema 与版本号一致（与 0008/0009/0010 的真实 downgrade 同风格）。
    """
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS `cost_usage` (
              `id` BIGINT AUTO_INCREMENT PRIMARY KEY,
              `ts` DOUBLE NOT NULL,
              `request_id` VARCHAR(64) NOT NULL DEFAULT '',
              `model` VARCHAR(128) NOT NULL,
              `profile` VARCHAR(16) NOT NULL DEFAULT 'main',
              `prompt_tokens` BIGINT NOT NULL DEFAULT 0,
              `completion_tokens` BIGINT NOT NULL DEFAULT 0,
              `cache_read_tokens` BIGINT NOT NULL DEFAULT 0,
              `cost_cny` DOUBLE NOT NULL DEFAULT 0,
              INDEX idx_cost_usage_ts (`ts`)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
    )
