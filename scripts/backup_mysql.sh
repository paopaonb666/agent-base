#!/usr/bin/env bash
# MySQL 逻辑备份脚本（WP2 条目 25，配合 docs/deployment.md「备份与恢复」）。
#
# 用法：
#   MYSQL_HOST=127.0.0.1 MYSQL_USER=root MYSQL_PASSWORD=... MYSQL_DATABASE=agent_base \
#     scripts/backup_mysql.sh
#
# 环境变量（缺省值对齐 .env.example / docker-compose）：
#   MYSQL_HOST / MYSQL_PORT / MYSQL_USER / MYSQL_PASSWORD / MYSQL_DATABASE
#   BACKUP_DIR（默认 ./backups/mysql）
#   BACKUP_KEEP_DAYS（默认 7，按文件 mtime 清理旧备份）
#
# 说明：
# - --single-transaction 对 InnoDB 做一致性快照，不锁表；
# - 凭据按 MySQL option-file 规则转义并写入临时 defaults 文件（600 权限，
#   退出即删），不出现在命令行；
# - 先写临时文件，gzip -t 校验通过后再原子 rename 为最终备份；失败不留残片；
# - 恢复步骤见 docs/deployment.md（gunzip | mysql）。
set -euo pipefail

MYSQL_HOST="${MYSQL_HOST:-127.0.0.1}"
MYSQL_PORT="${MYSQL_PORT:-3306}"
MYSQL_USER="${MYSQL_USER:-root}"
MYSQL_PASSWORD="${MYSQL_PASSWORD:-}"
MYSQL_DATABASE="${MYSQL_DATABASE:-agent_base}"
BACKUP_DIR="${BACKUP_DIR:-./backups/mysql}"
BACKUP_KEEP_DAYS="${BACKUP_KEEP_DAYS:-7}"

if [[ -z "${MYSQL_PASSWORD}" ]]; then
  echo "backup_mysql.sh: MYSQL_PASSWORD 不能为空" >&2
  exit 1
fi
if ! command -v mysqldump >/dev/null 2>&1; then
  echo "backup_mysql.sh: 未找到 mysqldump（请安装 mysql-client 或使用 docker compose exec mysql）" >&2
  exit 1
fi

# MySQL option-file 值转义：反斜杠、双引号、换行/回车/制表符按解析规则转义，
# 并用双引号包裹，避免密码中的 #、空格、引号破坏 defaults 文件结构。
mysql_option_quote() {
  local value="$1"
  value="${value//\\/\\\\}"
  value="${value//\"/\\\"}"
  value="${value//$'\n'/\\n}"
  value="${value//$'\r'/\\r}"
  value="${value//$'\t'/\\t}"
  printf -v "$2" '"%s"' "${value}"
}

mysql_option_quote "${MYSQL_HOST}" HOST_OPT
mysql_option_quote "${MYSQL_PORT}" PORT_OPT
mysql_option_quote "${MYSQL_USER}" USER_OPT
mysql_option_quote "${MYSQL_PASSWORD}" PASSWORD_OPT

mkdir -p "${BACKUP_DIR}"
umask 077
CNF="$(mktemp)"
TMP_OUT=""
trap 'rm -f "${CNF}" ${TMP_OUT:+"${TMP_OUT}"}' EXIT
{
  printf '[client]\n'
  printf 'host=%s\n' "${HOST_OPT}"
  printf 'port=%s\n' "${PORT_OPT}"
  printf 'user=%s\n' "${USER_OPT}"
  printf 'password=%s\n' "${PASSWORD_OPT}"
} >"${CNF}"

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${BACKUP_DIR}/${MYSQL_DATABASE}-${STAMP}.sql.gz"
TMP_OUT="$(mktemp "${BACKUP_DIR}/.${MYSQL_DATABASE}-${STAMP}.XXXXXX")"
mysqldump \
  --defaults-extra-file="${CNF}" \
  --single-transaction \
  --quick \
  --routines \
  --triggers \
  --events \
  --set-gtid-purged=OFF \
  "${MYSQL_DATABASE}" | gzip -9 >"${TMP_OUT}"
gzip -t "${TMP_OUT}"
mv -f "${TMP_OUT}" "${OUT}"
TMP_OUT=""

if [[ "${BACKUP_KEEP_DAYS}" =~ ^[0-9]+$ ]] && [[ "${BACKUP_KEEP_DAYS}" -gt 0 ]]; then
  find "${BACKUP_DIR}" -type f -name "${MYSQL_DATABASE}-*.sql.gz" \
    -mtime +"${BACKUP_KEEP_DAYS}" -delete
fi

echo "backup written: ${OUT}"
