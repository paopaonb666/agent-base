"""记忆表的 MySQL DDL 单一来源（S3 收敛）。

MySQL 5.7 兼容约束：TEXT 不设默认值、索引用内联 KEY、显式
ENGINE/CHARSET（与 filestore/toollog 一致）。alembic 迁移链（alembic/
versions/）面向已受管的生产库；运行时按本文件惰性自举（幂等建表）。
新增表/列时：先改这里，再补一条 alembic 迁移保持一致——不允许出现
两份各自漂移的 DDL。
"""

# ─────────────────────────────── DDL ───────────────────────────────
# MySQL 5.7 兼容约束：TEXT 不设默认值、索引用内联 KEY、显式
# ENGINE/CHARSET（与 filestore/toollog 一致）。

_MYSQL_DDLS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS memories (
      memory_id VARCHAR(40) PRIMARY KEY,
      user_id VARCHAR(64) NOT NULL,
      agent_id VARCHAR(64) NOT NULL DEFAULT '',
      kind VARCHAR(16) NOT NULL,
      content LONGTEXT NOT NULL,
      tags_json LONGTEXT NOT NULL,
      embedding BLOB,
      embedding_dim INT NULL,
      salience DOUBLE NOT NULL DEFAULT 0.5,
      status VARCHAR(16) NOT NULL DEFAULT 'active',
      source_thread_id VARCHAR(190) NOT NULL DEFAULT '',
      source_refs_json LONGTEXT NOT NULL,
      created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      last_accessed_at TIMESTAMP NULL,
      access_count INT NOT NULL DEFAULT 0,
      KEY idx_mem_scope (user_id, status),
      KEY idx_mem_agent (user_id, agent_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_blocks (
      user_id VARCHAR(64) NOT NULL,
      agent_id VARCHAR(64) NOT NULL,
      label VARCHAR(64) NOT NULL,
      content LONGTEXT NOT NULL,
      char_limit INT NOT NULL DEFAULT 2000,
      version INT NOT NULL DEFAULT 0,
      updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (user_id, agent_id, label)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS session_summaries (
      user_id VARCHAR(64) NOT NULL,
      thread_id VARCHAR(190) NOT NULL,
      summary LONGTEXT NOT NULL,
      agent_id VARCHAR(64) NOT NULL DEFAULT '',
      covered_message_count INT NOT NULL DEFAULT 0,
      updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (user_id, thread_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS node_summaries (
      user_id VARCHAR(64) NOT NULL,
      node_id VARCHAR(32) NOT NULL,
      summary LONGTEXT NOT NULL,
      agent_id VARCHAR(64) NOT NULL DEFAULT '',
      covered_message_count INT NOT NULL DEFAULT 0,
      updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (user_id, node_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS doc_chunks (
      chunk_id VARCHAR(40) PRIMARY KEY,
      file_id VARCHAR(32) NOT NULL,
      thread_id VARCHAR(190) NOT NULL DEFAULT '',
      user_id VARCHAR(64) NOT NULL,
      agent_id VARCHAR(64) NOT NULL DEFAULT '',
      ordinal INT NOT NULL DEFAULT 0,
      text LONGTEXT NOT NULL,
      offsets_json LONGTEXT,
      embedding BLOB,
      embedding_dim INT NULL,
      created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      KEY idx_chunks_user (user_id),
      KEY idx_chunks_file (file_id),
      KEY idx_chunks_thread (thread_id)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_ops (
      op_id VARCHAR(40) NOT NULL,
      seq BIGINT NOT NULL AUTO_INCREMENT,
      op VARCHAR(32) NOT NULL,
      user_id VARCHAR(64) NOT NULL DEFAULT '',
      agent_id VARCHAR(64) NOT NULL DEFAULT '',
      thread_id VARCHAR(190) NOT NULL DEFAULT '',
      detail_json LONGTEXT NOT NULL,
      status VARCHAR(16) NOT NULL DEFAULT 'ok',
      error_text LONGTEXT,
      duration_ms INT NOT NULL DEFAULT 0,
      created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (op_id),
      KEY idx_ops_seq (seq)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_versions (
      version_id VARCHAR(40) NOT NULL,
      seq BIGINT NOT NULL AUTO_INCREMENT,
      memory_id VARCHAR(40) NOT NULL,
      user_id VARCHAR(64) NOT NULL,
      op VARCHAR(16) NOT NULL,
      content LONGTEXT NOT NULL,
      previous_content LONGTEXT,
      status VARCHAR(16) NOT NULL DEFAULT 'active',
      created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
      PRIMARY KEY (version_id),
      -- MySQL 要求 AUTO_INCREMENT 列自身带索引；复合索引里 seq 不是首列不算。
      KEY idx_versions_seq (seq),
      KEY idx_versions_memory (memory_id, seq)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
    """,
)
