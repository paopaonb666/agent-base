"""基座表 DDL（MySQL 单一来源）。

与 ``src/agent_base/core/storage/*`` 的实现同步；MySQL 侧由运行时惰性
建表。alembic 0008/0009/0010 与本节内容对应。

MySQL 约束：带小数精度的时间列，``DEFAULT CURRENT_TIMESTAMP`` 必须写
**同样精度**（``TIMESTAMP(6)`` 配 ``CURRENT_TIMESTAMP(6)``），否则报
``1067 Invalid default value``。校验发生在建表语句的列定义阶段，先于
"表是否已存在"的判断——所以 ``IF NOT EXISTS`` 挡不住它，已迁移的库
同样会在 ``_ensure_tables`` 的第一条语句上失败。

标识符同理：MySQL 8.0 的保留字（如 ``cursor``）作列名时必须反引号，
DDL 与引用该列的 DML（``sql_base.py``）要保持一致。
"""

from __future__ import annotations

_THREAD_INDEX_MYSQL = """
CREATE TABLE IF NOT EXISTS thread_index (
  thread_id VARCHAR(190) NOT NULL,
  user_id VARCHAR(64) NOT NULL,
  module VARCHAR(64) NOT NULL DEFAULT '',
  title LONGTEXT NOT NULL,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (thread_id),
  KEY idx_thread_index_user (user_id, module, updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

_MESSAGE_NODES_MYSQL = """
CREATE TABLE IF NOT EXISTS message_nodes (
  node_id VARCHAR(32) NOT NULL,
  seq BIGINT NOT NULL DEFAULT 0,
  thread_id VARCHAR(190) NOT NULL,
  parent_id VARCHAR(32) NULL,
  msg_id VARCHAR(64) NOT NULL DEFAULT '',
  role VARCHAR(16) NOT NULL,
  content LONGTEXT NOT NULL,
  content_json INT NOT NULL DEFAULT 0,
  tool_calls_json LONGTEXT NOT NULL,
  tool_call_id VARCHAR(64) NOT NULL DEFAULT '',
  name VARCHAR(128) NOT NULL DEFAULT '',
  status VARCHAR(16) NOT NULL DEFAULT '',
  attachments_json LONGTEXT NOT NULL,
  label VARCHAR(120) NOT NULL DEFAULT '',
  starred INT NOT NULL DEFAULT 0,
  archived INT NOT NULL DEFAULT 0,
  created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
  deleted_at TIMESTAMP NULL,
  PRIMARY KEY (node_id),
  KEY idx_nodes_thread (thread_id, seq),
  KEY idx_nodes_parent (thread_id, parent_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

# 会话消息树的活跃叶子指针（ADR-013）：独立小表而不是给 thread_index 加
# 列——指针是树层的独立状态，新表走 CREATE IF NOT EXISTS，旧库零迁移；
# 指针必须持久化（HF chat-ui 的教训：活跃分支只存内存，刷新即回第一支）。
_TREE_POINTERS_MYSQL = """
CREATE TABLE IF NOT EXISTS tree_pointers (
  thread_id VARCHAR(190) NOT NULL,
  current_node_id VARCHAR(32) NOT NULL,
  updated_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (thread_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

_PLAN_SNAPSHOTS_MYSQL = """
CREATE TABLE IF NOT EXISTS plan_snapshots (
  thread_id VARCHAR(190) NOT NULL,
  module VARCHAR(64) NOT NULL DEFAULT '',
  tasks_json LONGTEXT NOT NULL,
  -- cursor 是 MySQL 8.0.3+ 的保留字（R4-7 之前的老版本不保留）：必须反引号。
  `cursor` BIGINT NOT NULL DEFAULT 0,
  replans BIGINT NOT NULL DEFAULT 0,
  updated_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (thread_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

# outbox 事件表（WP2 条目 23）：业务写与事件同库，WP3 relay 轮询未发布行。
_OUTBOX_EVENTS_MYSQL = """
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

# 任务消费幂等表（WP2 条目 24）：worker 消费前 INSERT IGNORE 占位。
_TASK_IDEMPOTENCY_MYSQL = """
CREATE TABLE IF NOT EXISTS task_idempotency (
  task_id VARCHAR(128) NOT NULL,
  status VARCHAR(16) NOT NULL DEFAULT 'pending',
  result_ref VARCHAR(255) NOT NULL DEFAULT '',
  created_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  updated_at TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (task_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

_MYSQL_DDLS = (
    _THREAD_INDEX_MYSQL,
    _MESSAGE_NODES_MYSQL,
    _TREE_POINTERS_MYSQL,
    _PLAN_SNAPSHOTS_MYSQL,
    _OUTBOX_EVENTS_MYSQL,
    _TASK_IDEMPOTENCY_MYSQL,
)
