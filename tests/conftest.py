"""pytest 会话级夹具：测试环境的全局隔离约定。"""

import os

# 默认后端已改为 mysql（生产语义：对话持久化；ADR-016 起 sqlite 已移除）。
# 测试必须显式选择自己需要的后端——否则每次 pytest 都会尝试连本机 MySQL。
os.environ.setdefault("CHECKPOINTER_BACKEND", "memory")

# Redis 共享状态服务默认开启（ADR-012），但核心套件不依赖它：默认关闭，
# 全部能力回退进程内实现；integration 标记的 Redis 测试自己显式开启并
# 连接（CI 的 test job 挂了 redis 服务容器）。
os.environ.setdefault("REDIS_ENABLED", "false")

# 日志外送队列（ADR-015）默认关闭；本机 .env 为验收开启后（LOG_QUEUE_ENABLED=
# true），读 .env 的测试（create_app() 全量组合）不得去连真实 RabbitMQ——
# 与 REDIS_ENABLED 同口径：核心套件零 broker 依赖，连接类用例自带替身。
os.environ.setdefault("LOG_QUEUE_ENABLED", "false")
