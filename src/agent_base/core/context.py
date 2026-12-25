"""基座级上下文引擎（H3 / P1-4）。

这是与记忆无关的**通用上下文保护**，从 ``memory/context.py`` 提升而来：
任何模块的图在把持久化历史发给模型之前都应当经过它，而不是只有 chat
模块独享。两个职责：

- **注入型系统消息识别**（``injected_kind`` / ``is_injected_system``）：
  server 层注入的记忆上下文与附件全文以约定的标记前缀开头；修剪逻辑靠
  前缀区分"轮轮累积的注入块"与真实历史。没有标记的 system 消息（如
  writer 模板的临时拼装，不落库）不受去重影响。
- **模型输入修剪**（``build_model_input``）：全量历史去"注入型系统消息"
  （只保留本轮最新一条）+ token 预算修剪（保尾部、工具调用序列不拆散）。
  checkpointer 里的全量历史刻意不动——它是 recall 语义的载体，修剪只
  影响"本轮给模型看什么"。

记忆语义的注入块**组装**仍在 ``memory/context.py``（画像/记忆块/摘要/
召回是记忆子系统的领域知识）；本模块只负责"给模型看什么"的通用规则。
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import ToolMessage

# 注入型系统消息的标记前缀。server 层注入时必须以它开头；修剪逻辑靠
# 它区分"轮轮累积的注入块"与真实历史。
MEMORY_CONTEXT_PREFIX = "【长期记忆上下文】"
# 冻结注入段（成本治理 T2.1）：画像/记忆块/摘要线程内快照，逐轮逐字节
# 相同。build_model_input 把它提升到模型输入头部——供应商前缀缓存按
# 最长公共前缀命中，稳定的头部让历史体的缓存跨轮持续增长。
# （目录 #19：会话摘要已从冻结段挪出——摘要每 ~12 条消息推进一次新
# 节点，曾经让 frozen 的快照键随之变化、整段头部缓存周期性重建；现在
# 摘要走独立贴尾块，frozen 只留线程内真正不变的画像与记忆块。）
MEMORY_CONTEXT_FROZEN_PREFIX = "【长期记忆上下文·固定】"
# 会话摘要贴尾块（目录 #19）：非冻结注入段——回溯收集时与召回/附件
# 同侧（连续段一起保留），历史副本照常剔除。
MEMORY_SUMMARY_PREFIX = "【长期记忆·会话摘要】"
ATTACHMENT_CONTEXT_PREFIX = "以下是用户上传的附件内容"

# token 近似估算系数（DeepSeek 系 tokenizer 的经验值：中文约 0.6 token/字，
# ASCII 约 0.25 token/字符，即 ~4 字符/token）。估算宁大勿小——宁可早
# 修剪也不要静默撑爆上下文。
_CJK_TOKEN_PER_CHAR = 0.6
_ASCII_TOKEN_PER_CHAR = 0.25

# CJK 判定区段（0.6 中文系数）：统一表意文字及其扩展/兼容区、CJK 标点、
# 日文假名、韩文音节、全角形式。此前只认 U+4E00-9FFF——中文标点（，。）
# 与全角字符按 ASCII 0.25 计，标点在中文文本中占比可观，系统性低估
# 违背"宁大勿小"（账本 C2，2026-11-22）。
_CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x3000, 0x303F),  # CJK 标点符号（，。、《》）
    (0x3040, 0x30FF),  # 日文假名
    (0x3400, 0x4DBF),  # CJK 扩展 A
    (0x4E00, 0x9FFF),  # CJK 统一表意文字
    (0xAC00, 0xD7A3),  # 韩文音节
    (0xF900, 0xFAFF),  # CJK 兼容表意文字
    (0xFF00, 0xFFEF),  # 全角形式（！？ＡＢ１２）
)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


# 与 _is_cjk_char 同一区段表的预编译正则（perf，2026-12-25）：逐字符
# Python 循环在每次 build_model_input 对全部历史消息扫一遍（千字符级
# 文本 ≈ 上万次 _is_cjk_char 调用），一次 C 速 findall 快 1-2 个数量级。
_CJK_CHAR_RE = re.compile("[" + "".join(f"\\U{lo:08X}-\\U{hi:08X}" for lo, hi in _CJK_RANGES) + "]")


# 旧工具结果折叠（目录 #32）：最近 N 个工具轮的结果保持原样，更早的
# ToolMessage 内容替换为占位——同一任务内每次往返重发全部历史工具
# 结果（web_fetch 20k 正文级）是工具重会话的最大单项。占位是**新副本**
# （tool_call_id/name 保留，配对完整性不受影响），原对象不动——
# checkpointer 全量历史仍是 recall 语义载体。
_TOOL_FOLD_KEEP_ROUNDS = 2


def _fold_old_tool_results(body: list[Any]) -> list[Any]:
    """把超出最近 N 轮的 ToolMessage 内容折叠为占位（不改原列表元素）。

    工具轮 = AI(tool_calls) 及其后随的 ToolMessage 组；按轮计而不按条
    计——同一轮多工具调用的结果要么全保留要么全折叠，不拆散一轮。
    """
    ai_rounds = [
        i
        for i, m in enumerate(body)
        if getattr(m, "type", "") == "ai" and getattr(m, "tool_calls", None)
    ]
    if len(ai_rounds) <= _TOOL_FOLD_KEEP_ROUNDS:
        return body
    boundary = ai_rounds[-_TOOL_FOLD_KEEP_ROUNDS]
    out: list[Any] = []
    for i, message in enumerate(body):
        if i < boundary and getattr(message, "type", "") == "tool":
            out.append(
                ToolMessage(
                    content=f"[工具结果已省略，共 {len(_content_text(message.content))} 字符]",
                    tool_call_id=getattr(message, "tool_call_id", ""),
                    name=getattr(message, "name", "") or None,
                )
            )
        else:
            out.append(message)
    return out


def estimate_tokens(text: str, *, ascii_per_char: float = _ASCII_TOKEN_PER_CHAR) -> int:
    """CJK 感知的粗略 token 估算（不引入分词器依赖）。

    ``ascii_per_char``（目录 #21）：工具结果多为 JSON/代码（实际 ~3 字符
    /token），tool 消息用 0.3 系数校准——统一 0.25 低估 ~25%，叠加 #20
    的漏算会让工具重会话超修剪目标甚至超窗整包重发。
    """
    if not text:
        return 0
    if text.isascii():
        # 快路径：纯 ASCII 文本（工具 JSON/代码的主流形态）零扫描。
        return int(len(text) * ascii_per_char)
    cjk = len(_CJK_CHAR_RE.findall(text))
    return int(cjk * _CJK_TOKEN_PER_CHAR + (len(text) - cjk) * ascii_per_char)


def _content_text(content: Any) -> str:
    """多段 content（部分 provider 的多模态结构）拼接出文本段。"""
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def injected_kind(message: Any) -> str | None:
    """返回消息的注入类型（匹配的标记前缀）；非注入消息返回 None。"""
    if getattr(message, "type", "") != "system":
        return None
    content = _content_text(message.content)
    if content.startswith(MEMORY_CONTEXT_FROZEN_PREFIX):
        return MEMORY_CONTEXT_FROZEN_PREFIX
    if content.startswith(MEMORY_SUMMARY_PREFIX):
        return MEMORY_SUMMARY_PREFIX
    if content.startswith(MEMORY_CONTEXT_PREFIX):
        return MEMORY_CONTEXT_PREFIX
    if content.startswith(ATTACHMENT_CONTEXT_PREFIX):
        return ATTACHMENT_CONTEXT_PREFIX
    return None


def is_injected_system(message: Any) -> bool:
    """判断一条消息是否是"注入型"系统消息（记忆上下文 / 附件全文）。"""
    return injected_kind(message) is not None


def build_model_input(messages: list[Any], *, max_tokens: int) -> list[Any]:
    """构造发给模型的输入：冻结提升 + 注入去重 + 预算修剪（不改原列表）。

    - **冻结段提升**（T2.1）：冻结注入段（画像/记忆块/摘要快照）取最后
      一条（本轮的）提升到输入**头部**，历史副本全部剔除——头部逐轮
      逐字节稳定，供应商前缀缓存从第二轮起覆盖全部历史；
    - 其余注入型系统消息（本轮召回/附件全文）只保留**最后一条 human
      之前的连续段**（贴尾注入：它们逐轮变化，放在尾部只牺牲自己之后
      的缓存，不动历史），历史里的全部剔除——否则会随 checkpoint 轮轮
      累积，把上下文撑爆；
    - 从尾部按 token 预算保留近期消息（冻结头部不计入预算——它受组装
      期预算约束）；修剪边界**轮对齐**（T2.2 目录 #18）：贪心切点向前
      推进到下一条真实 human（用户轮起点），kept 体变成"整轮拼接"——
      轮内新增消息装进剩余预算时切点一字节不动（天然滞回），长会话的
      供应商前缀缓存从头部持续命中；对齐丢弃的比贪心多（宁少勿超），
      但不得越过本轮贴尾注入区（F1）。修剪边界不得落在工具调用序列
      中间：起点是 ToolMessage 时向后扩界，把配对的 AIMessage(tool_calls)
      整轮纳入（预算让位于配对完整性，最多多保留一个工具轮）；
    - **旧工具结果折叠**（目录 #32）：超出最近 2 个工具轮的 ToolMessage
      内容替换为占位副本（tool_call_id/name 保留，配对完整；原对象
      不动）——chat 与 planner 的工具重会话都经此受益；
    - 至少保留最后一条消息（单条超预算的极端情况原样保留；若它是
      ToolMessage 则按上一条规则向后扩界到配对的 AIMessage）。
    """
    if not messages:
        return []

    # 0) 冻结段提升：最后一条冻结注入是"本轮的"，历史副本不进模型输入。
    frozen_index = next(
        (
            i
            for i in range(len(messages) - 1, -1, -1)
            if injected_kind(messages[i]) == MEMORY_CONTEXT_FROZEN_PREFIX
        ),
        None,
    )
    frozen_message = messages[frozen_index] if frozen_index is not None else None

    # 1) 注入去重：只保留"本轮"的贴尾注入段——最后一条 human 消息之前
    #    的连续**非冻结**注入段（召回块 + 附件全文都可能在本轮注入，必须
    #    同时保留；UI 实测缺陷 F1）。历史轮次的注入块一律剔除。
    last_human = max(
        (i for i, message in enumerate(messages) if getattr(message, "type", "") == "human"),
        default=None,
    )
    current_injections: set[int] = set()
    if last_human is not None:
        i = last_human - 1
        while (
            i >= 0
            and injected_kind(messages[i]) is not None
            and injected_kind(messages[i]) != MEMORY_CONTEXT_FROZEN_PREFIX
        ):
            current_injections.add(i)
            i -= 1
    kept_indices = [
        i
        for i, message in enumerate(messages)
        if injected_kind(message) is None or i in current_injections
    ]

    # 2) token 预算：从尾部向前累积。
    def token_of(index: int) -> int:
        message = messages[index]
        text = _content_text(message.content)
        # tool 消息用 0.3 的 ASCII 系数（目录 #21：JSON/代码 ~3 字符/token，
        # 统一 0.25 低估 ~25%——与 #20 叠加会让工具重会话超窗整包重发）。
        ascii_per_char = 0.3 if getattr(message, "type", "") == "tool" else _ASCII_TOKEN_PER_CHAR
        total = estimate_tokens(text, ascii_per_char=ascii_per_char) + 4  # 每条消息的固定开销
        # AIMessage 的 tool_calls（工具名+args JSON）也占输入（目录 #20）：
        # 此前零计数，工具重会话实际输入被低估 20-40%。
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, default=str))
        return total

    total = 0
    cut = 0  # kept_indices 里保留的起点
    for run in range(len(kept_indices) - 1, -1, -1):
        index = kept_indices[run]
        total += token_of(index)
        if total > max_tokens and run < len(kept_indices) - 1:
            # 超预算且至少保住最后一条；从这个更早的消息开始丢弃。
            cut = run + 1
            break

    # 2.5) 修剪边界轮对齐（目录 #18）：贪心切点**向前**推进到下一条真实
    #    human（用户轮起点）——kept 体变成"整轮拼接"，轮内新增消息装进
    #    剩余预算时切点一字节不动（天然滞回），只在"下一个整轮装不下"
    #    时才前移一次，前缀缓存从头部持续命中。对齐丢弃的比贪心多（宁
    #    少勿超），这是有意的：漂移的代价是每轮全量缓存失效。不得越过
    #    本轮贴尾注入区（F1：注入块必须随本轮保留）——天花板用 kept
    #    位置表达（cut 是 kept_indices 的下标，注入块必然排在 kept 的最
    #    后几格）：cut 只能停在注入区起点之前；无注入区时最多对齐到最
    #    后一条（与贪心的保底一致）。
    injection_kept_positions = [
        position for position, index in enumerate(kept_indices) if index in current_injections
    ]
    injection_floor = (
        min(injection_kept_positions) if injection_kept_positions else len(kept_indices)
    )
    # 轮对齐只在"下一条真实 human 存在"时进行——原实现无目标时一路推进到
    # 注入区起点/结尾：切点越过最后一条 human 的会话（修剪已丢光头部 human，
    # 或 planner produced 这种纯 AI+Tool 序列）会把 kept 丢到只剩一条甚至
    # 推过结尾，令 step 3 的 kept_indices[cut] 越界 IndexError（账本 C1，
    # 2026-11-22：聊天工具超重轮与 planner produced 均可复现）。上限
    # len(kept_indices)-1 与"至少保留最后一条"的保底对齐。
    next_human = next(
        (
            position
            for position in range(cut, len(kept_indices))
            if getattr(messages[kept_indices[position]], "type", "") == "human"
        ),
        None,
    )
    if cut > 0 and next_human is not None:
        aligned = min(injection_floor, next_human, len(kept_indices) - 1)
        cut = max(cut, aligned)

    # 3) 修剪边界安全：起点不得是 ToolMessage——它的 AIMessage(tool_calls)
    #    已被裁掉，输入会以孤儿 tool 消息开头，上游（DeepSeek/OpenAI）以
    #    "tool must follow tool_calls" 400 拒绝。向**后**扩界而不是向前
    #    pop：把配对的 AIMessage(tool_calls) 连同其工具结果整轮纳入，预算
    #    让位于配对完整性（最多多保留一个工具轮）。旧的向前 pop 在 cut 落进
    #    最后一轮工具结果时会把 kept 砍到只剩一条孤儿 tool——`len(kept)>1`
    #    的守卫恰在此刻放行（17e25e3b 线程实测复现）。tool 的配对
    #    AIMessage 在 kept_indices 中必然紧邻其前，回退一步即落在安全边界。
    while cut > 0 and getattr(messages[kept_indices[cut]], "type", "") == "tool":
        cut -= 1

    body = [messages[i] for i in kept_indices[cut:]]
    # 旧工具结果折叠（目录 #32）：早轮工具输出换占位副本（配对完整，
    # 原对象不动）；最近 2 轮保持原样供模型衔接。
    body = _fold_old_tool_results(body)
    # 悬挂剥除（parity-05）：非末尾的无结果 ai(tool_calls) 不进输入。
    body = _strip_dangling_tool_calls(body)
    # 冻结段置顶：与本轮贴尾注入互不干扰，二者合计构成完整注入面。
    return ([frozen_message] if frozen_message is not None else []) + body


def _strip_dangling_tool_calls(body: list[Any]) -> list[Any]:
    """剥除非末尾的悬挂 AI(tool_calls)（parity-05，2026-11-23）。

    取消/中断落在工具轮中途时，state 里留下无结果的 ``ai(tool_calls)``
    ——后续新 invoke 的模型输入以「tool must follow tool_calls」被
    provider 400 拒绝（该分支此后每轮必炸，java 镜像同病已修
    stripDanglingToolCalls）。末尾悬挂形态保留：它是即将执行的在途
    工具轮（graph 调度语义），剥掉反而破坏审批门/工具节点的续跑。
    """
    answered: set[str] = set()
    for message in body:
        if getattr(message, "type", "") == "tool":
            answered.add(str(getattr(message, "tool_call_id", "")))
    kept: list[Any] = []
    for message in body:
        calls = getattr(message, "tool_calls", None) or []
        if (
            getattr(message, "type", "") == "ai"
            and calls
            and message is not body[-1]
            and not all(str(tc.get("id")) in answered for tc in calls)
        ):
            continue
        kept.append(message)
    return kept


# 多段 content 的文本提取的公开别名（planner 等模块复用）。
content_text = _content_text


__all__ = [
    "ATTACHMENT_CONTEXT_PREFIX",
    "MEMORY_CONTEXT_FROZEN_PREFIX",
    "MEMORY_CONTEXT_PREFIX",
    "MEMORY_SUMMARY_PREFIX",
    "build_model_input",
    "content_text",
    "estimate_tokens",
    "injected_kind",
    "is_injected_system",
]
