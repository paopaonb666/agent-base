"""message_nodes + tree_pointers 会话消息树（ADR-013）。

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-04

说明
----
会话从线性历史升级为消息树：任意消息节点可分出岔路（从此分岔 / 编辑
重发 / 重新生成都是"在指定节点下 append 子节点"的特例），前端侧边
树面板可视化整棵树并对子树做维护（重命名 / 星标 / 归档 / 软删恢复 /
导出）。``tree_pointers`` 持久化每个会话的活跃叶子指针——活跃分支
指针必须落库（HF chat-ui 的教训：只存内存，刷新即回第一分支）。

DDL 与 ``core/storage/ddl.py`` 单一来源同步维护；sqlite 无 alembic，
运行时按 DDL 自举（新表零迁移）。建表用 ``CREATE TABLE IF NOT EXISTS``
原始 SQL（与 0008/0009 同款惯例，审查 P2-6 的修正）：MySQL 部署的
真实升级路径是"运行时惰性建表先行"（mysql_backend ``_ensure_tables``
），应用先跑、表已被惰性建出后，alembic 再执行本迁移不能因
"表已存在"炸掉——迁移必须与惰性建表幂等共存。
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """升级 schema：新建消息树表与指针表（IF NOT EXISTS 幂等）。"""
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS `message_nodes` (
              `node_id` VARCHAR(32) NOT NULL,
              `seq` BIGINT NOT NULL DEFAULT 0,
              `thread_id` VARCHAR(190) NOT NULL,
              `parent_id` VARCHAR(32) NULL,
              `msg_id` VARCHAR(64) NOT NULL DEFAULT '',
              `role` VARCHAR(16) NOT NULL,
              `content` LONGTEXT NOT NULL,
              `content_json` INT NOT NULL DEFAULT 0,
              `tool_calls_json` LONGTEXT NOT NULL,
              `tool_call_id` VARCHAR(64) NOT NULL DEFAULT '',
              `name` VARCHAR(128) NOT NULL DEFAULT '',
              `status` VARCHAR(16) NOT NULL DEFAULT '',
              `attachments_json` LONGTEXT NOT NULL,
              `label` VARCHAR(120) NOT NULL DEFAULT '',
              `starred` INT NOT NULL DEFAULT 0,
              `archived` INT NOT NULL DEFAULT 0,
              `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              `deleted_at` TIMESTAMP NULL,
              PRIMARY KEY (`node_id`),
              KEY `idx_nodes_thread` (`thread_id`, `seq`),
              KEY `idx_nodes_parent` (`thread_id`, `parent_id`)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
    )
    op.execute(
        sa.text(
            """
            CREATE TABLE IF NOT EXISTS `tree_pointers` (
              `thread_id` VARCHAR(190) NOT NULL,
              `current_node_id` VARCHAR(32) NOT NULL,
              `updated_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
              PRIMARY KEY (`thread_id`)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        )
    )


def downgrade() -> None:
    """降级 schema：删除消息树表与指针表（消息历史退回 checkpointer）。"""
    op.execute(sa.text("DROP TABLE IF EXISTS `tree_pointers`"))
    op.execute(sa.text("DROP TABLE IF EXISTS `message_nodes`"))
