"""
Antigravity API Client - Handles communication with Google's Antigravity API
处理与 Google Antigravity API 的通信
"""

import asyncio
import hashlib
import json
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Callable, Set, Tuple

from fastapi import Response
from config import (
    get_antigravity_api_url,
    get_auto_ban_error_codes,
    get_request_log_enabled,
    get_request_log_error_codes,
    get_usage_log_enabled,
)
from log import log

from src.credential_manager import (
    add_credential,
    get_valid_credential,
    refresh_token,
    should_refresh_token,
    update_credential_state,
)
from src.google_oauth_api import (
    fetch_project_id_and_tier,
    normalize_project_id,
)
from src.httpx_client import stream_post_async, post_async
from src.models import Model, model_to_dict
from src.storage.database import get_database
from src.utils import ANTIGRAVITY_USER_AGENT
from src.session_cache import derive_session_key
from src.usage_log import (
    extract_usage_tokens,
    new_request_id,
    record_usage_log,
)
from src.request_body_log import record_request_body

# 导入共同的基础功能
from src.api.utils import (
    handle_error_with_retry,
    get_retry_config,
    is_uberproxy_lockdown_error,
    record_api_call_success,
    record_api_call_error,
    parse_and_log_cooldown,
)

# ==================== 全局模型枚举缓存 ====================
# 从上游 fetchAvailableModels 响应学习 model_id -> 真实 MODEL_* 枚举（对齐 CLIProxyAPI v8.1.18）。
# 未命中缓存时绝不把原始模型 ID 塞进 labels.model_enum。
_MODEL_ENUM_CACHE: Dict[str, str] = {}
_CASCADE_UUID_NAMESPACE = uuid.UUID("6ba7b812-9dad-11d1-80b4-00c04fd430c8")


def _cache_model_enums(raw_models: Dict[str, Any]) -> None:
    """从 fetchAvailableModels 的 models 字典中缓存 model_id -> enum 映射。"""
    if not isinstance(raw_models, dict):
        return
    for model_id, entry in raw_models.items():
        if not isinstance(model_id, str) or not isinstance(entry, dict):
            continue
        enum_val = entry.get("model")
        if isinstance(enum_val, str) and enum_val.strip():
            _MODEL_ENUM_CACHE[model_id.strip().lower()] = enum_val.strip()


def _lookup_model_enum(model: str) -> str:
    """查询上游通告的真实 model_enum；未命中时返回空串（调用方应省略 model_enum 键）。"""
    if not model:
        return ""
    return _MODEL_ENUM_CACHE.get(model.strip().lower(), "")


def _hash_antigravity_session_id(seed: str) -> str:
    """按 FNV-1a 64-bit 有符号整数派生 sessionId（对齐 CLIProxyAPI HashAntigravitySessionID）。"""
    h = 0xCBF29CE484222325
    for byte in seed.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    if h >= 0x8000000000000000:
        h -= 0x10000000000000000
    return str(h)


def _derive_cascade_uuid(seed: str) -> str:
    """派生合法 UUIDv5 cascade_id（或无种子时生成 UUIDv4）。"""
    if seed:
        return str(uuid.uuid5(_CASCADE_UUID_NAMESPACE, seed))
    return str(uuid.uuid4())


def _count_agent_progress(contents: Any) -> Tuple[int, int, bool]:
    """统计对话轮次与工具结果数（对齐 CLIProxyAPI antigravityAgentProgress）。

    Returns:
        (turns, results, has_prior_model_turn)
    """
    turns = 0
    results = 0
    has_prior_model_turn = False
    if not isinstance(contents, list):
        return turns, results, has_prior_model_turn
    for content in contents:
        if not isinstance(content, dict):
            continue
        role = str(content.get("role") or "").strip().lower()
        is_model = role in ("model", "assistant")
        if is_model:
            has_prior_model_turn = True
        generated = False
        parts = content.get("parts")
        if isinstance(parts, list):
            for part in parts:
                if not isinstance(part, dict):
                    continue
                if isinstance(part.get("functionResponse"), dict) or isinstance(part.get("function_response"), dict):
                    results += 1
                elif is_model:
                    generated = True
        if generated:
            turns += 1
    return turns, results, has_prior_model_turn


def _is_anthropic_model(model: str) -> bool:
    return "claude" in (model or "").lower()


def _should_use_stream_for_non_stream(model: str) -> bool:
    """对齐 CLIProxyAPI v8.1.18 Execute：Claude / gemini-3-pro / image 非流式改走 SSE 聚合。"""
    lowered = (model or "").lower()
    return (
        _is_anthropic_model(lowered)
        or "gemini-3-pro" in lowered
        or "gemini-3.1-flash-image" in lowered
    )


async def _ensure_credential_project_id(
    email: str,
    credential_data: Dict[str, Any],
) -> str:
    """确保凭证具备有效的上游 project_id；若缺失或为本地占位符，自动拉取并回写数据库。"""
    existing = normalize_project_id(credential_data.get("project_id"))
    if existing:
        return existing

    access_token = credential_data.get("access_token") or credential_data.get("token")
    if not access_token:
        return ""

    try:
        api_base_url = await get_antigravity_api_url()
        discovered_pid, discovered_tier = await fetch_project_id_and_tier(
            access_token=access_token,
            user_agent=ANTIGRAVITY_USER_AGENT,
            api_base_url=api_base_url,
        )
        clean_pid = normalize_project_id(discovered_pid)
        if clean_pid:
            credential_data["project_id"] = clean_pid
            if email:
                state_update: Dict[str, Any] = {"project_id": clean_pid}
                if discovered_tier:
                    state_update["tier"] = discovered_tier
                await update_credential_state(email, state_update)
                log.info(f"[ANTIGRAVITY] 已为凭证 {email} 自动补齐真实 project_id: {clean_pid}")
            return clean_pid
    except Exception as e:
        log.warning(f"[ANTIGRAVITY] 自动发现凭证 {email} project_id 失败: {e}")
    return ""


def _extract_first_user_text(request_payload: Dict[str, Any]) -> str:
    contents = request_payload.get("contents", [])
    if not isinstance(contents, list):
        return ""
    for content in contents:
        if not isinstance(content, dict) or content.get("role") != "user":
            continue
        parts = content.get("parts", [])
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict) and part.get("text"):
                return str(part["text"])
    return ""


def _generate_request_id(
    cascade_id: str,
    trajectory_id: str,
    last_step: int,
    *,
    is_image: bool = False,
) -> str:
    """构造官方形态的 requestId（对齐 CLIProxyAPI v8.1.18）：
    - 普通请求: `agent/{cascade_uuid}/{unixMs}/{trajectory_uuid}/{last_step + 1}`
    - 图片生成: `image_gen/{unixMs}/{uuid}/0`
    """
    ts_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if is_image:
        return f"image_gen/{ts_ms}/{uuid.uuid4()}/0"
    return f"agent/{cascade_id}/{ts_ms}/{trajectory_id}/{last_step + 1}"


def _build_labels(
    model: str,
    cascade_id: str,
    trajectory_id: str,
    turns: int,
    last_step: int,
    has_prior_model_turn: bool = False,
) -> Dict[str, str]:
    """构建官方上下文标签元数据（键序严格对齐 CLIProxyAPI antigravity_payload_order.go）。"""
    model_lower = (model or "").lower()
    used_claude = _is_anthropic_model(model_lower)
    used_claude_conservative = used_claude or has_prior_model_turn
    used_non_gemini = "gemini" not in model_lower
    model_enum = _lookup_model_enum(model)

    labels: Dict[str, str] = {
        "cascade_id": cascade_id,
        "last_step_index": str(last_step),
    }
    if model_enum:
        labels["model_enum"] = model_enum
    labels.update({
        "request_id": f"{trajectory_id}-{turns}",
        "root_cascade_id": cascade_id,
        "trajectory_id": trajectory_id,
        "used_claude": str(used_claude).lower(),
        "used_claude_conservative": str(used_claude_conservative).lower(),
        "used_non_gemini_model": str(used_non_gemini).lower(),
    })
    return labels


def _has_function_tool(tools: Any) -> bool:
    """判断 tools 列表中是否存在函数类工具声明。"""
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if isinstance(tool, dict) and (
            tool.get("functionDeclarations") or tool.get("function_declarations")
        ):
            return True
    return False


def _contents_have_tool_interactions(contents: Any) -> bool:
    """判断 contents 历史中是否存在工具调用上下文。"""
    if not isinstance(contents, list):
        return False
    for content in contents:
        if not isinstance(content, dict):
            continue
        parts = content.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict) and (
                "functionCall" in part
                or "function_call" in part
                or "functionResponse" in part
                or "function_response" in part
            ):
                return True
    return False


def _should_forward_antigravity_header(header_name: str) -> bool:
    """判断是否向 Antigravity 上游透传该请求头。

    对齐 CLIProxyAPI v8.1.18 & Hub 2.36.0：
    - 严禁向 daily-cloudcode-pa / cloudcode-pa 透传 x-goog-user-project、
      x-session-id / x-client-name / x-machine-id 等非标头；
    - 仅放行官方原生请求头与分布式追踪标头。
    """
    normalized = header_name.strip().lower()
    if not normalized:
        return False
    if normalized.startswith("x-b3-"):
        return True
    return normalized in {
        "traceparent",
        "tracestate",
        "x-cloud-trace-context",
        "x-goog-request-params",
        "x-goog-request-reason",
        "x-vertex-ai-llm-shared-request-type",
        "x-request-id",
    }


def _sanitize_antigravity_headers(extra_headers: Optional[Dict[str, str]]) -> Dict[str, str]:
    if not extra_headers:
        return {}
    sanitized: Dict[str, str] = {}
    for key, value in extra_headers.items():
        if _should_forward_antigravity_header(key):
            sanitized[key] = value
    return sanitized


async def wrap_cli_request(
    gemini_request: Dict[str, Any],
    model: str,
    project_id: str,
    credential_scope: str = "",
) -> Tuple[Dict[str, Any], str]:
    """
    将 Gemini 格式请求包装成 Antigravity CLI 格式（对齐 CLIProxyAPI v8.1.18 官方 v1internal 信封）。
    返回 (payload, request_id)。

    顶层信封严格遵循官方键序: project -> requestId -> request -> model -> userAgent -> requestType。
    """
    inner = dict(gemini_request)
    # 剥离上游禁止的内部控制字段（对齐 Hub 2.36.0 ccpahttp.shallowCloneAndStamp）
    for forbidden_key in ("stream", "service_account", "serviceAccount"):
        inner.pop(forbidden_key, None)

    first_user_text = _extract_first_user_text(inner)
    is_image_request = "image" in (model or "").lower()
    turns, results, has_prior_model_turn = _count_agent_progress(inner.get("contents"))
    last_step = turns + results

    # 派生规范 UUIDv5/v4 cascade_id 与 trajectory_id，并按账号作用域隔离
    incoming_session = str(inner.get("sessionId") or inner.pop("session_id", "") or "").strip()
    cascade_seed = ""
    if incoming_session:
        cascade_seed = f"{credential_scope}\x00session\x00{incoming_session}"
    elif first_user_text:
        cascade_seed = f"{credential_scope}\x00content\x00{first_user_text}"
    cascade_id = _derive_cascade_uuid(cascade_seed)
    trajectory_id = str(uuid.uuid4())

    if is_image_request:
        request_id = _generate_request_id(cascade_id, trajectory_id, last_step, is_image=True)
        inner.pop("tools", None)
        inner.pop("toolConfig", None)
        inner.pop("labels", None)
    else:
        inner["sessionId"] = _hash_antigravity_session_id(cascade_id)
        request_id = _generate_request_id(cascade_id, trajectory_id, last_step, is_image=False)
        inner["labels"] = _build_labels(
            model=model,
            cascade_id=cascade_id,
            trajectory_id=trajectory_id,
            turns=turns,
            last_step=last_step,
            has_prior_model_turn=has_prior_model_turn,
        )

        tools = inner.get("tools")
        has_tools = _has_function_tool(tools)
        if has_tools:
            # 循环依赖，延迟导入
            from src.converter.antigravity_fix import _split_tools_single_function
            if isinstance(tools, list):
                inner["tools"] = _split_tools_single_function(tools)
        else:
            # 孤立悬挂的 toolConfig（无对应 tools）会引发上游 400 INVALID_ARGUMENT
            inner.pop("toolConfig", None)

    # 内部 request 拓扑对齐 CLIProxyAPI antigravity_payload_order.go:
    # contents -> systemInstruction -> tools -> labels -> generationConfig -> sessionId -> toolConfig -> 其余
    inner = _align_inner_request_topology(inner)

    clean_project_id = normalize_project_id(project_id)
    payload: Dict[str, Any] = {}
    if clean_project_id:
        payload["project"] = clean_project_id
    payload["requestId"] = request_id
    payload["request"] = inner
    payload["model"] = model
    payload["userAgent"] = "antigravity"
    payload["requestType"] = "image_gen" if is_image_request else "agent"
    return payload, request_id


def _rotate_payload_for_credential(
    payload: Dict[str, Any],
    model: str,
    project_id: str,
    credential_scope: str = "",
) -> None:
    """跨账号切换凭证重试时更新 project 并轮换 cascade/trajectory/requestId/sessionId，防止跨账号元数据泄漏。"""
    clean_pid = normalize_project_id(project_id)
    if clean_pid:
        payload["project"] = clean_pid
    else:
        payload.pop("project", None)

    is_image_request = "image" in (model or "").lower()
    inner = payload.get("request")
    if not isinstance(inner, dict):
        return

    turns, results, has_prior_model_turn = _count_agent_progress(inner.get("contents"))
    last_step = turns + results
    if is_image_request:
        payload["requestId"] = _generate_request_id("", "", last_step, is_image=True)
        return

    new_cascade = str(uuid.uuid4())
    new_trajectory = str(uuid.uuid4())
    inner["sessionId"] = _hash_antigravity_session_id(new_cascade)
    inner["labels"] = _build_labels(
        model=model,
        cascade_id=new_cascade,
        trajectory_id=new_trajectory,
        turns=turns,
        last_step=last_step,
        has_prior_model_turn=has_prior_model_turn,
    )
    payload["requestId"] = _generate_request_id(new_cascade, new_trajectory, last_step, is_image=False)


def _align_inner_request_topology(inner: Dict[str, Any]) -> Dict[str, Any]:
    """内部 request 严格按官方键序重组:
    contents -> systemInstruction -> tools -> labels -> generationConfig -> sessionId -> toolConfig -> 其余
    """
    key_order = [
        "contents",
        "systemInstruction",
        "tools",
        "labels",
        "generationConfig",
        "sessionId",
        "toolConfig",
    ]
    reordered: Dict[str, Any] = {}
    for key in key_order:
        if key in inner:
            reordered[key] = inner.pop(key)
    # 其余未知/扩展字段保留在末尾
    for key, value in inner.items():
        if key not in reordered:
            reordered[key] = value
    return reordered


# ==================== 辅助函数 ====================

def build_antigravity_headers(
    access_token: str,
    extra_headers: Optional[Dict[str, str]] = None,
    model_name: str = "",
) -> Dict[str, str]:
    """构建 Antigravity CLI API 请求头（对齐 CLIProxyAPI v8.1.18 官方 Hub 最小出站头集合）。"""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
        "User-Agent": ANTIGRAVITY_USER_AGENT,
        "Accept-Encoding": "gzip",
    }

    for key, value in _sanitize_antigravity_headers(extra_headers).items():
        headers.setdefault(key, value)

    return headers


def _is_retryable_status(status_code: int, disable_error_codes: List[int]) -> bool:
    """统一判断是否属于可重试状态码（含 500/502/503/504 临时错误及 429 限流）。"""
    return status_code in (429, 500, 502, 503, 504) or status_code in disable_error_codes


def _merge_sse_chunks_to_unary(raw_chunks: List[str]) -> Optional[Dict[str, Any]]:
    """将 v1internal SSE 数据行聚合为单条标准 v1internal unary JSON 响应（供 Claude / Gemini-3-Pro 非流式使用）。"""
    merged_parts: List[Dict[str, Any]] = []
    finish_reason: Optional[str] = None
    safety_ratings: Any = None
    grounding_metadata: Any = None
    citation_metadata: Any = None
    usage_metadata: Any = None
    model_version: Optional[str] = None
    response_id: Optional[str] = None
    trace_id: Optional[str] = None
    had_payload = False

    def _append_part(part: Dict[str, Any]) -> None:
        if not isinstance(part, dict):
            return
        # 纯文本/纯思考文本连续合并，保留 thoughtSignature 与工具调用/媒体原样边界
        is_mergeable_text = (
            "text" in part
            and isinstance(part.get("text"), str)
            and "functionCall" not in part
            and "functionResponse" not in part
            and "inlineData" not in part
            and "fileData" not in part
            and "executableCode" not in part
            and "codeExecutionResult" not in part
        )
        if is_mergeable_text and merged_parts:
            prev = merged_parts[-1]
            prev_is_text = (
                "text" in prev
                and isinstance(prev.get("text"), str)
                and "functionCall" not in prev
                and "functionResponse" not in prev
                and "inlineData" not in prev
                and "fileData" not in prev
                and "executableCode" not in prev
                and "codeExecutionResult" not in prev
            )
            if (
                prev_is_text
                and bool(prev.get("thought")) == bool(part.get("thought"))
                and "thoughtSignature" not in prev
            ):
                prev["text"] += part["text"]
                if "thoughtSignature" in part:
                    prev["thoughtSignature"] = part["thoughtSignature"]
                return
        merged_parts.append(dict(part))

    for line in raw_chunks:
        text = line.strip()
        if not text or not text.startswith("data:"):
            continue
        data_str = text[5:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            obj = json.loads(data_str)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        had_payload = True
        if isinstance(obj.get("traceId"), str):
            trace_id = obj["traceId"]
        inner = obj.get("response") if isinstance(obj.get("response"), dict) else obj
        if isinstance(inner.get("usageMetadata"), dict):
            usage_metadata = inner["usageMetadata"]
        if isinstance(inner.get("modelVersion"), str):
            model_version = inner["modelVersion"]
        if isinstance(inner.get("responseId"), str):
            response_id = inner["responseId"]
        candidates = inner.get("candidates")
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            cand = candidates[0]
            content = cand.get("content")
            if isinstance(content, dict) and isinstance(content.get("parts"), list):
                for part in content["parts"]:
                    _append_part(part)
            if cand.get("finishReason"):
                finish_reason = cand["finishReason"]
            if cand.get("safetyRatings") is not None:
                safety_ratings = cand["safetyRatings"]
            if cand.get("groundingMetadata") is not None:
                grounding_metadata = cand["groundingMetadata"]
            if cand.get("citationMetadata") is not None:
                citation_metadata = cand["citationMetadata"]

    if not had_payload:
        return None

    candidate: Dict[str, Any] = {
        "content": {
            "role": "model",
            "parts": merged_parts,
        },
        "index": 0,
    }
    if finish_reason:
        candidate["finishReason"] = finish_reason
    if safety_ratings is not None:
        candidate["safetyRatings"] = safety_ratings
    if grounding_metadata is not None:
        candidate["groundingMetadata"] = grounding_metadata
    if citation_metadata is not None:
        candidate["citationMetadata"] = citation_metadata

    response_inner: Dict[str, Any] = {"candidates": [candidate]}
    if usage_metadata is not None:
        response_inner["usageMetadata"] = usage_metadata
    if model_version is not None:
        response_inner["modelVersion"] = model_version
    if response_id is not None:
        response_inner["responseId"] = response_id

    envelope: Dict[str, Any] = {"response": response_inner}
    if trace_id is not None:
        envelope["traceId"] = trace_id
    return envelope


async def _execute_non_stream_via_sse(
    body: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    log_ctx: Optional[Dict[str, Any]] = None,
) -> Response:
    """通过 stream_request (alt=sse) 执行非流式请求并聚合成单个 JSON Response。"""
    chunks: List[str] = []
    async for item in stream_request(body=body, native=False, headers=headers, log_ctx=log_ctx):
        if isinstance(item, Response):
            return item
        if isinstance(item, bytes):
            chunks.append(item.decode("utf-8", errors="replace"))
        elif isinstance(item, str):
            chunks.append(item)

    merged = _merge_sse_chunks_to_unary(chunks)
    if merged is None:
        return Response(
            content=json.dumps({"error": "服务返回空回复"}),
            status_code=500,
            media_type="application/json",
        )
    return Response(
        content=json.dumps(merged, ensure_ascii=False),
        status_code=200,
        media_type="application/json",
    )


async def _switch_credential_for_retry(
    *,
    next_cred_task: Optional[asyncio.Task],
    retry_interval: float,
    refresh_credential_fast: Callable[[], Any],
    apply_cred_result: Callable[[Tuple[str, Dict[str, Any]]], Any],
    log_prefix: str,
) -> Tuple[bool, Optional[asyncio.Task]]:
    """优先使用预热凭证，失败后退回同步刷新。"""
    if next_cred_task is not None:
        try:
            cred_result = await next_cred_task
            next_cred_task = None
            if cred_result and await apply_cred_result(cred_result):
                await asyncio.sleep(retry_interval)
                return True, next_cred_task
        except Exception as e:
            log.warning(f"{log_prefix} 预热凭证任务失败: {e}")
            next_cred_task = None

    await asyncio.sleep(retry_interval)
    if await refresh_credential_fast():
        return True, next_cred_task

    return False, next_cred_task


# ==================== 新的流式和非流式请求函数 ====================

def _derive_session_key(model_name: str, body: Dict[str, Any]) -> Optional[str]:
    """从 API 请求体派生会话 key（凭证亲和 cache 模式使用）

    body 格式: {"model": ..., "request": <Gemini 规范化请求>}
    hash(模型 + systemInstruction 或 第一条 user 消息) —— 后者必须是经过所有格式处理后的内容
    """
    inner = body.get("request") if isinstance(body.get("request"), dict) else body
    return derive_session_key(model_name, inner)


def _base_log_entry(
    model_name: str,
    email: str,
    is_stream: bool,
    log_ctx: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """构建请求日志条目的公共字段

    model_name: 后端实际使用的真实模型名（映射后）
    log_ctx.client_model: 客户端请求的原始模型名（可能带功能前缀）
    """
    ctx = log_ctx or {}
    return {
        "request_id": ctx.get("request_id") or new_request_id(),
        "api_format": ctx.get("api_format", ""),
        "client_ip": ctx.get("client_ip", ""),
        "model_name": ctx.get("client_model") or model_name,
        "upstream_model_name": model_name,
        "credential_email": email,
        "is_stream": is_stream,
    }


async def _record_request_body_detail(
    status_code: int,
    error_message: str,
    log_entry: Dict[str, Any],
    *,
    url: str,
    headers: Optional[Dict[str, str]],
    payload: Any,
    response_body: str,
    is_stream: bool,
) -> str:
    """
    请求体详细日志：开关开启且状态码命中配置错误码时写盘（JSON 文件），
    数据库只保存文件索引路径。任何异常不影响主流程。
    """
    try:
        if not await get_request_log_enabled():
            return ""
        if status_code not in await get_request_log_error_codes():
            return ""

        rel_path = await record_request_body(
            request_id=str(log_entry.get("request_id", "")),
            model_name=str(log_entry.get("model_name", "")),
            upstream_model_name=str(log_entry.get("upstream_model_name", "")),
            credential_email=str(log_entry.get("credential_email", "")),
            is_stream=is_stream,
            status_code=status_code,
            url=url,
            headers=headers,
            payload=payload,
            response_body=response_body,
            error_message=error_message,
        )
        return rel_path or ""
    except Exception as e:
        log.debug(f"请求体详细日志写入失败（不影响主流程）: {e}")
        return ""


async def stream_request(
    body: Dict[str, Any],
    native: bool = False,
    headers: Optional[Dict[str, str]] = None,
    log_ctx: Optional[Dict[str, Any]] = None,
):
    """
    流式请求函数

    Args:
        body: 请求体
        native: 是否返回原生bytes流，False则返回str流
        headers: 额外的请求头

    Yields:
        Response对象（错误时）或 bytes流/str流（成功时）
    """
    model_name = body.get("model", "")

    # 请求日志：开始时间与基础条目（成功/失败均会记录一次）
    log_entry = _base_log_entry(model_name, "", True, log_ctx)
    log_start_time = time.time()

    # 凭证亲和: 从请求内容派生会话 key
    session_key = _derive_session_key(model_name, body)

    # 1. 获取有效凭证
    cred_result = await get_valid_credential(
        model_name=model_name, session_key=session_key
    )

    if not cred_result:
        # 如果返回值是None，直接返回错误500
        log.error("[ANTIGRAVITY STREAM] 当前无可用凭证")
        log_entry.update({
            "status_code": 500, "success": False,
            "error_message": "当前无可用凭证", "use_time": time.time() - log_start_time,
        })
        await record_usage_log(log_entry)
        yield Response(
            content=json.dumps({"error": "当前无可用凭证"}),
            status_code=500,
            media_type="application/json"
        )
        return

    current_file, credential_data = cred_result
    log_entry["credential_email"] = current_file
    access_token = credential_data.get("access_token") or credential_data.get("token")

    if not access_token:
        log.error(f"[ANTIGRAVITY STREAM] No access token in credential: {current_file}")
        # 记录失败日志（含涉及的凭证）
        log_entry.update({
            "status_code": 500, "success": False,
            "error_message": "凭证中没有访问令牌", "use_time": time.time() - log_start_time,
        })
        await record_usage_log(log_entry)
        yield Response(
            content=json.dumps({"error": "凭证中没有访问令牌"}),
            status_code=500,
            media_type="application/json"
        )
        return

    project_id = await _ensure_credential_project_id(current_file, credential_data)

    # 2. 构建URL和请求头（端点来自配置，支持面板热更新）
    target_url = f"{await get_antigravity_api_url()}/v1internal:streamGenerateContent?alt=sse"

    auth_headers = build_antigravity_headers(access_token, headers, model_name)

    # 构建 CLI 格式请求体
    inner_request = body.get("request", body)
    final_payload, _ = await wrap_cli_request(
        inner_request,
        model_name,
        project_id,
        credential_scope=current_file,
    )

    # 3. 调用stream_post_async进行请求
    retry_config = await get_retry_config()
    max_retries = retry_config["max_retries"]
    retry_interval = retry_config["retry_interval"]

    DISABLE_ERROR_CODES = await get_auto_ban_error_codes()  # 禁用凭证的错误码
    last_error_response = None  # 记录最后一次的错误响应
    last_error_body = ""  # 详细日志：最后一次的错误响应体
    next_cred_task = None  # 预热的下一个凭证任务
    excluded_emails: Set[str] = {current_file} if current_file else set()
    retried_401 = False  # 当前凭证是否已执行过一次 401 强制刷新重试

    # 内部函数：快速更新凭证(更新token/project_id并轮换跨账号追踪ID)
    async def refresh_credential_fast(strict_exclude: bool = False):
        nonlocal current_file, credential_data, access_token, auth_headers, project_id, final_payload, retried_401
        next_result = await get_valid_credential(
            model_name=model_name,
            session_key=session_key,
            exclude_emails=excluded_emails,
        )
        if not next_result and not strict_exclude:
            # 若排除已尝试凭证后无候选，退回不排除（例如仅有一个可用凭证时的普通重试）
            next_result = await get_valid_credential(
                model_name=model_name, session_key=session_key
            )
        if not next_result:
            return None
        new_file, new_cred_data = next_result
        if new_file:
            excluded_emails.add(new_file)
        new_token = new_cred_data.get("access_token") or new_cred_data.get("token")
        if not new_token:
            return None
        current_file = new_file
        credential_data = new_cred_data
        access_token = new_token
        project_id = await _ensure_credential_project_id(current_file, credential_data)
        auth_headers["Authorization"] = f"Bearer {access_token}"
        _rotate_payload_for_credential(final_payload, model_name, project_id, current_file)
        retried_401 = False
        return True

    async def refresh_credential_fast_strict():
        return await refresh_credential_fast(strict_exclude=True)

    async def apply_cred_result(next_result: Tuple[str, Dict[str, Any]]) -> bool:
        nonlocal current_file, credential_data, access_token, project_id, auth_headers, final_payload, retried_401
        new_file, new_cred_data = next_result
        if new_file:
            excluded_emails.add(new_file)
        new_token = new_cred_data.get("access_token") or new_cred_data.get("token")
        if not new_token:
            return False
        current_file = new_file
        credential_data = new_cred_data
        access_token = new_token
        project_id = await _ensure_credential_project_id(current_file, credential_data)
        auth_headers["Authorization"] = f"Bearer {access_token}"
        _rotate_payload_for_credential(final_payload, model_name, project_id, current_file)
        retried_401 = False
        return True

    attempt = 0
    while attempt <= max_retries:
        success_recorded = False  # 标记是否已记录成功
        need_retry = False  # 标记是否需要重试
        same_cred_401_retry = False  # 标记是否已通过 401 刷新令牌同凭证重试
        switched_404 = False  # 标记 404 已完成切凭证，直接进入下一次循环
        usage_tokens: Dict[str, int] = {}  # 从流中提取的 token 用量
        attempt_start_time = time.time()  # 本次上游调用开始时间

        async def _log_stream_result(status_code: int, success: bool, error_message: str = "") -> None:
            """
            写入一次上游调用的请求日志（调用一次谷歌 API 产生一条日志；
            重试会在后续 attempt 各自再记一条，属于正常行为）。
            """
            # 请求体详细日志：命中配置错误码时写盘，数据库只存文件索引
            request_log_file = await _record_request_body_detail(
                status_code,
                error_message,
                log_entry,
                url=target_url,
                headers=auth_headers,
                payload=final_payload,
                response_body=last_error_body,
                is_stream=True,
            )

            # 每条日志记录本次调用实际使用的凭证
            await record_usage_log({
                **log_entry,
                "credential_email": current_file,
                "status_code": status_code,
                "success": success,
                "use_time": time.time() - attempt_start_time,
                "error_message": error_message[:500],
                "request_log_file": request_log_file,
                **usage_tokens,
            })

        try:
            async for chunk in stream_post_async(
                url=target_url,
                body=final_payload,
                native=native,
                headers=auth_headers
            ):
                # 判断是否是Response对象
                if isinstance(chunk, Response):
                    status_code = chunk.status_code
                    last_error_response = chunk  # 记录最后一次错误

                    # 缓存错误解析结果,避免重复decode
                    error_body = None
                    try:
                        error_body = chunk.body.decode('utf-8') if isinstance(chunk.body, bytes) else str(chunk.body)
                    except Exception:
                        error_body = ""
                    last_error_body = error_body or ""

                    # 401 未授权：先对同一凭证强制刷新一次 access_token 并重试，避免刚过期就误封
                    if status_code == 401 and not retried_401:
                        retried_401 = True
                        log.warning(
                            f"[ANTIGRAVITY STREAM] 凭证 {current_file} 返回 401，强制刷新访问令牌后同凭证重试一次"
                        )
                        refreshed = await refresh_token(credential_data, current_file)
                        new_token = (
                            (refreshed.get("access_token") or refreshed.get("token"))
                            if isinstance(refreshed, dict)
                            else None
                        )
                        if new_token:
                            credential_data = refreshed
                            access_token = new_token
                            auth_headers["Authorization"] = f"Bearer {access_token}"
                            same_cred_401_retry = True
                            break

                    # Google UberProxy / Sandbox Service Lockdown 403：端点被封禁而非单账号故障，严禁误封凭证池
                    if is_uberproxy_lockdown_error(status_code, error_body):
                        log.error(
                            "[ANTIGRAVITY STREAM] 上游返回 Google UberProxy Sandbox Service Lockdown (403 / Error Code 69)，"
                            "当前端点不可用于外部账号，跳过自动禁用凭证并直接返回原始 403。"
                            "请确认 ANTIGRAVITY_API_URL 已指向 https://daily-cloudcode-pa.googleapis.com"
                        )
                        await _log_stream_result(status_code, False, error_body[:500] or "HTTP 403 UberProxy Lockdown")
                        yield chunk
                        return

                    # 404 模型不可用：立即更新该凭证的模型列表，并尝试切换到其他支持该模型的凭证重试
                    if status_code == 404:
                        log.warning(
                            f"[ANTIGRAVITY STREAM] 模型 {model_name} 在凭证 {current_file} 上返回 404，更新凭证模型列表并尝试切换凭证"
                        )
                        await _handle_model_not_found_for_credential(current_file, model_name)
                        await _log_stream_result(status_code, False, error_body[:500] or "HTTP 404")

                        if attempt < max_retries:
                            switched, next_cred_task = await _switch_credential_for_retry(
                                next_cred_task=None,
                                retry_interval=0.0,
                                refresh_credential_fast=refresh_credential_fast_strict,
                                apply_cred_result=apply_cred_result,
                                log_prefix="[ANTIGRAVITY STREAM]",
                            )
                            if switched:
                                log.info(
                                    f"[ANTIGRAVITY STREAM] 404 已切换至新凭证 {current_file} 重试 (attempt {attempt + 2}/{max_retries + 1})"
                                )
                                switched_404 = True
                                break
                        log.error(f"[ANTIGRAVITY STREAM] 无其他支持模型 {model_name} 的凭证，返回 404")
                        yield chunk
                        return

                    # 如果错误码是 429/500/502/503/504 或者在禁用码当中，做好记录后进行重试
                    if _is_retryable_status(status_code, DISABLE_ERROR_CODES):
                        log.warning(f"[ANTIGRAVITY STREAM] 流式请求失败 (status={status_code}), 凭证: {current_file}, 响应: {error_body[:500] if error_body else '无'}")

                        # 解析冷却时间
                        cooldown_until = None
                        if (status_code == 429 or status_code == 503) and error_body:
                            try:
                                cooldown_until = await parse_and_log_cooldown(error_body)
                            except Exception:
                                pass

                        # 预热下一个凭证
                        if next_cred_task is None and attempt < max_retries:
                            next_cred_task = asyncio.create_task(
                                get_valid_credential(
                                    model_name=model_name,
                                    session_key=session_key,
                                    exclude_emails=excluded_emails,
                                )
                            )

                        # 记录错误并切换凭证
                        await record_api_call_error(current_file, status_code, cooldown_until, model_name=model_name,
                            error_message=error_body
                        )
                        # 本次上游调用产生一条日志（重试会再各记一条）
                        await _log_stream_result(status_code, False, error_body[:500] or f"HTTP {status_code}")

                        # 检查是否应该重试
                        should_retry = await handle_error_with_retry(
                            status_code,
                            current_file,
                            retry_config["retry_enabled"],
                            attempt,
                            max_retries,
                            retry_interval,
                            allow_auto_ban=True,
                        )

                        if should_retry and attempt < max_retries:
                            need_retry = True
                            break  # 跳出内层循环，准备重试
                        else:
                            # 不重试，直接返回原始错误
                            log.error(f"[ANTIGRAVITY STREAM] 达到最大重试次数或不应重试，返回原始错误")
                            yield chunk
                            return
                    else:
                        # 错误码不在禁用码当中，直接返回，无需重试
                        log.error(f"[ANTIGRAVITY STREAM] 流式请求失败，非重试错误码 (status={status_code}), 凭证: {current_file}, 响应: {error_body[:500] if error_body else '无'}")
                        await record_api_call_error(current_file, status_code, None, model_name=model_name,
                            error_message=error_body
                        )
                        await _log_stream_result(status_code, False, error_body[:500] or f"HTTP {status_code}")
                        yield chunk
                        return
                else:
                    # 不是Response，说明是真流，直接yield返回
                    # 只在第一个chunk时记录成功
                    if not success_recorded:
                        await record_api_call_success(current_file, model_name=model_name)
                        success_recorded = True
                        log.debug(f"[ANTIGRAVITY STREAM] 开始接收流式响应，模型: {model_name}")

                    # 从流块中提取 token 用量（热路径优化）：
                    # usageMetadata 几乎只出现在流尾块。先用低开销的子串探测，
                    # 命中才做完整 JSON 解析，避免对每个 chunk 两次 json.loads
                    if native is False and "usageMetadata" in chunk:
                        extracted = extract_usage_tokens(chunk)
                        if extracted:
                            usage_tokens = extracted

                    yield chunk

            # 401 强制刷新后同凭证立即重试（不消耗 failover 次数）
            if same_cred_401_retry:
                continue

            # 404 已完成切换凭证，直接进入下一次尝试
            if switched_404:
                attempt += 1
                continue

            # 流式请求完成，检查结果
            if success_recorded:
                log.debug(f"[ANTIGRAVITY STREAM] 流式响应完成，模型: {model_name}")
                await _log_stream_result(200, True)
                return
            elif not need_retry:
                # 没有收到任何数据（空回复），需要重试
                log.warning(f"[ANTIGRAVITY STREAM] 收到空回复，无任何内容，凭证: {current_file}")
                await record_api_call_error(current_file, 200, None, model_name=model_name,
                    error_message="Empty response from API"
                )
                # 本次上游调用（空回复）产生一条日志
                await _log_stream_result(200, False, "Empty response from API")

                if attempt < max_retries:
                    need_retry = True
                else:
                    log.error(f"[ANTIGRAVITY STREAM] 空回复达到最大重试次数")
                    yield Response(
                        content=json.dumps({"error": "服务返回空回复"}),
                        status_code=500,
                        media_type="application/json"
                    )
                    return

            # 统一处理重试
            if need_retry:
                log.info(f"[ANTIGRAVITY STREAM] 重试请求 (attempt {attempt + 2}/{max_retries + 1})...")

                switched, next_cred_task = await _switch_credential_for_retry(
                    next_cred_task=next_cred_task,
                    retry_interval=retry_interval,
                    refresh_credential_fast=refresh_credential_fast,
                    apply_cred_result=apply_cred_result,
                    log_prefix="[ANTIGRAVITY STREAM]",
                )
                if not switched:
                    # 换凭证失败时优先透传最后一次上游真实错误，避免把 403/429 掩盖成 500
                    log.error("[ANTIGRAVITY STREAM] 重试时无可用凭证或令牌")
                    if last_error_response is not None:
                        yield last_error_response
                    else:
                        yield Response(
                            content=json.dumps({"error": "当前无可用凭证"}),
                            status_code=500,
                            media_type="application/json"
                        )
                    return
                attempt += 1
                continue  # 重试

        except GeneratorExit:
            # 下游提前关闭了本生成器（转换器断流、抗截断续传、客户端断开等）。
            # 已收到上游数据却未走到正常收尾时，补记一条成功日志，避免请求
            # 日志丢失（issue #438）；GeneratorExit 不可吞，必须 re-raise
            if success_recorded:
                log.debug("[ANTIGRAVITY STREAM] 生成器被提前关闭，补记成功日志")
                await _log_stream_result(200, True)
            raise

        except Exception as e:
            log.error(f"[ANTIGRAVITY STREAM] 流式请求异常: {e}, 凭证: {current_file}")
            if attempt < max_retries:
                log.info(f"[ANTIGRAVITY STREAM] 异常后重试 (attempt {attempt + 2}/{max_retries + 1})...")
                # 本次上游调用（异常）产生一条日志
                await _log_stream_result(500, False, f"异常: {e}")
                await asyncio.sleep(retry_interval)
                attempt += 1
                continue
            else:
                # 所有重试都失败，返回最后一次的错误（如果有）
                log.error(f"[ANTIGRAVITY STREAM] 所有重试均失败，最后异常: {e}")
                await _log_stream_result(500, False, f"异常: {e}")
                if last_error_response:
                    yield last_error_response
                else:
                    # 如果没有记录到错误响应，返回500错误
                    yield Response(
                        content=json.dumps({"error": f"流式请求异常: {str(e)}"}),
                        status_code=500,
                        media_type="application/json"
                    )
                return

    # 所有重试均已耗尽（for循环正常结束）——每次上游调用均已各自记录日志，
    # 这里不额外记录，直接返回最后一次的错误响应
    log.error("[ANTIGRAVITY STREAM] 所有重试均失败")
    if last_error_response:
        yield last_error_response
    else:
        yield Response(
            content=json.dumps({"error": "请求失败，所有重试均已耗尽"}),
            status_code=429,
            media_type="application/json"
        )


async def non_stream_request(
    body: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    log_ctx: Optional[Dict[str, Any]] = None,
) -> Response:
    """
    非流式请求函数

    Args:
        body: 请求体
        headers: 额外的请求头
        log_ctx: 请求日志上下文（api_format / client_ip / request_id）

    Returns:
        Response对象
    """
    model_name = body.get("model", "")

    # 对齐 CLIProxyAPI v8.1.18：Claude / gemini-3-pro / image 非流式走 SSE 聚合通道，避免 unary 端点 500/400
    if _should_use_stream_for_non_stream(model_name):
        log.debug(f"[ANTIGRAVITY] 模型 {model_name} 非流式请求改走 SSE 聚合通道")
        return await _execute_non_stream_via_sse(body=body, headers=headers, log_ctx=log_ctx)

    # 请求日志：开始时间与基础条目（成功/失败均会记录一次）
    log_entry = _base_log_entry(model_name, "", False, log_ctx)
    log_start_time = time.time()

    # 详细日志上下文（发往上游的 URL/请求头/请求体；请求派发前为空）
    target_url = ""
    auth_headers: Optional[Dict[str, str]] = None
    final_payload: Dict[str, Any] = {}
    last_error_body = ""  # 详细日志：最后一次的错误响应体
    current_file = ""  # 当前使用的凭证（未获取前为空）
    attempt_start_time = time.time()  # 本次上游调用开始时间（循环内每次重置）

    async def _log_result(status_code: int, success: bool, response_content: Any = None, error_message: str = "") -> None:
        """
        写入一次上游调用的请求日志（调用一次谷歌 API 产生一条日志；
        重试会在后续 attempt 各自再记一条，属于正常行为）。
        """
        # 请求体详细日志：命中配置错误码时写盘，数据库只存文件索引
        request_log_file = await _record_request_body_detail(
            status_code,
            error_message,
            log_entry,
            url=target_url,
            headers=auth_headers,
            payload=final_payload,
            response_body=last_error_body,
            is_stream=False,
        )

        # usage_log 关闭时跳过 token 解析（避免无谓的整包 JSON 解析）
        tokens = {}
        if success and await get_usage_log_enabled():
            tokens = extract_usage_tokens(response_content)
        # 每条日志记录本次调用实际使用的凭证
        await record_usage_log({
            **log_entry,
            "credential_email": current_file,
            "status_code": status_code,
            "success": success,
            "use_time": time.time() - attempt_start_time,
            "error_message": error_message[:500],
            "request_log_file": request_log_file,
            **tokens,
        })

    # 凭证亲和: 从请求内容派生会话 key
    session_key = _derive_session_key(model_name, body)

    # 1. 获取有效凭证
    cred_result = await get_valid_credential(
        model_name=model_name, session_key=session_key
    )

    if not cred_result:
        # 如果返回值是None，直接返回错误500
        log.error("[ANTIGRAVITY] 当前无可用凭证")
        await _log_result(500, False, error_message="当前无可用凭证")
        return Response(
            content=json.dumps({"error": "当前无可用凭证"}),
            status_code=500,
            media_type="application/json"
        )

    current_file, credential_data = cred_result
    log_entry["credential_email"] = current_file
    access_token = credential_data.get("access_token") or credential_data.get("token")

    if not access_token:
        log.error(f"[ANTIGRAVITY] No access token in credential: {current_file}")
        # 记录失败日志（含涉及的凭证）
        await _log_result(500, False, error_message="凭证中没有访问令牌")
        return Response(
            content=json.dumps({"error": "凭证中没有访问令牌"}),
            status_code=500,
            media_type="application/json"
        )

    project_id = await _ensure_credential_project_id(current_file, credential_data)

    # 2. 构建URL和请求头（端点来自配置，支持面板热更新）
    target_url = f"{await get_antigravity_api_url()}/v1internal:generateContent"

    auth_headers = build_antigravity_headers(access_token, headers, model_name)

    # 构建 CLI 格式请求体
    inner_request = body.get("request", body)
    final_payload, _ = await wrap_cli_request(
        inner_request,
        model_name,
        project_id,
        credential_scope=current_file,
    )

    # 3. 调用post_async进行请求
    retry_config = await get_retry_config()
    max_retries = retry_config["max_retries"]
    retry_interval = retry_config["retry_interval"]

    DISABLE_ERROR_CODES = await get_auto_ban_error_codes()  # 禁用凭证的错误码
    last_error_response = None  # 记录最后一次的错误响应
    next_cred_task = None  # 预热的下一个凭证任务
    excluded_emails: Set[str] = {current_file} if current_file else set()
    retried_401 = False  # 当前凭证是否已执行过一次 401 强制刷新重试

    # 内部函数：快速更新凭证(更新token/project_id并轮换跨账号追踪ID)
    async def refresh_credential_fast(strict_exclude: bool = False):
        nonlocal current_file, credential_data, access_token, auth_headers, project_id, final_payload, retried_401
        next_result = await get_valid_credential(
            model_name=model_name,
            session_key=session_key,
            exclude_emails=excluded_emails,
        )
        if not next_result and not strict_exclude:
            next_result = await get_valid_credential(
                model_name=model_name, session_key=session_key
            )
        if not next_result:
            return None
        new_file, new_cred_data = next_result
        if new_file:
            excluded_emails.add(new_file)
        new_token = new_cred_data.get("access_token") or new_cred_data.get("token")
        if not new_token:
            return None
        current_file = new_file
        credential_data = new_cred_data
        access_token = new_token
        project_id = await _ensure_credential_project_id(current_file, credential_data)
        auth_headers["Authorization"] = f"Bearer {access_token}"
        _rotate_payload_for_credential(final_payload, model_name, project_id, current_file)
        retried_401 = False
        return True

    async def refresh_credential_fast_strict():
        return await refresh_credential_fast(strict_exclude=True)

    async def apply_cred_result(next_result: Tuple[str, Dict[str, Any]]) -> bool:
        nonlocal current_file, credential_data, access_token, project_id, auth_headers, final_payload, retried_401
        new_file, new_cred_data = next_result
        if new_file:
            excluded_emails.add(new_file)
        new_token = new_cred_data.get("access_token") or new_cred_data.get("token")
        if not new_token:
            return False
        current_file = new_file
        credential_data = new_cred_data
        access_token = new_token
        project_id = await _ensure_credential_project_id(current_file, credential_data)
        auth_headers["Authorization"] = f"Bearer {access_token}"
        _rotate_payload_for_credential(final_payload, model_name, project_id, current_file)
        retried_401 = False
        return True

    attempt = 0
    while attempt <= max_retries:
        need_retry = False  # 标记是否需要重试
        attempt_start_time = time.time()  # 本次上游调用开始时间

        try:
            response = await post_async(
                url=target_url,
                json=final_payload,
                headers=auth_headers
            )

            status_code = response.status_code

            # 成功
            if status_code == 200:
                # 检查是否为空回复
                if not response.content or len(response.content) == 0:
                    log.warning(f"[ANTIGRAVITY] 收到200响应但内容为空，凭证: {current_file}")

                    # 记录错误
                    await record_api_call_error(current_file, 200, None, model_name=model_name,
                        error_message="Empty response from API"
                    )
                    # 本次上游调用（空回复）产生一条日志
                    await _log_result(200, False, error_message="Empty response from API")

                    if attempt < max_retries:
                        need_retry = True
                    else:
                        log.error(f"[ANTIGRAVITY] 空回复达到最大重试次数")
                        return Response(
                            content=json.dumps({"error": "服务返回空回复"}),
                            status_code=500,
                            media_type="application/json"
                        )
                else:
                    # 正常响应
                    await record_api_call_success(current_file, model_name=model_name)
                    await _log_result(200, True, response_content=response.content)
                    return Response(
                        content=response.content,
                        status_code=200,
                        headers=dict(response.headers)
                    )

            # 失败 - 记录最后一次错误
            if status_code != 200:
                last_error_response = Response(
                    content=response.content,
                    status_code=status_code,
                    headers=dict(response.headers)
                )

                # 判断是否需要重试
                # 缓存错误文本,避免重复解析
                error_text = ""
                try:
                    error_text = response.text
                except Exception:
                    pass
                last_error_body = error_text

                # 401 未授权：先对同一凭证强制刷新一次 access_token 并重试，避免刚过期就误封
                if status_code == 401 and not retried_401:
                    retried_401 = True
                    log.warning(
                        f"[ANTIGRAVITY] 凭证 {current_file} 返回 401，强制刷新访问令牌后同凭证重试一次"
                    )
                    refreshed = await refresh_token(credential_data, current_file)
                    new_token = (
                        (refreshed.get("access_token") or refreshed.get("token"))
                        if isinstance(refreshed, dict)
                        else None
                    )
                    if new_token:
                        credential_data = refreshed
                        access_token = new_token
                        auth_headers["Authorization"] = f"Bearer {access_token}"
                        continue

                # Google UberProxy / Sandbox Service Lockdown 403：端点被封禁而非单账号故障，严禁误封凭证池
                if is_uberproxy_lockdown_error(status_code, error_text):
                    log.error(
                        "[ANTIGRAVITY] 上游返回 Google UberProxy Sandbox Service Lockdown (403 / Error Code 69)，"
                        "当前端点不可用于外部账号，跳过自动禁用凭证并直接返回原始 403。"
                        "请确认 ANTIGRAVITY_API_URL 已指向 https://daily-cloudcode-pa.googleapis.com"
                    )
                    await _log_result(status_code, False, error_message=error_text[:500] or "HTTP 403 UberProxy Lockdown")
                    return last_error_response

                # 404 模型不可用：立即更新该凭证的模型列表，并尝试切换到其他支持该模型的凭证重试
                if status_code == 404:
                    log.warning(
                        f"[ANTIGRAVITY] 模型 {model_name} 在凭证 {current_file} 上返回 404，更新凭证模型列表并尝试切换凭证"
                    )
                    await _handle_model_not_found_for_credential(current_file, model_name)
                    await _log_result(status_code, False, error_message=error_text[:500] or "HTTP 404")

                    if attempt < max_retries:
                        switched, next_cred_task = await _switch_credential_for_retry(
                            next_cred_task=None,
                            retry_interval=0.0,
                            refresh_credential_fast=refresh_credential_fast_strict,
                            apply_cred_result=apply_cred_result,
                            log_prefix="[ANTIGRAVITY]",
                        )
                        if switched:
                            log.info(
                                f"[ANTIGRAVITY] 404 已切换至新凭证 {current_file} 重试 (attempt {attempt + 2}/{max_retries + 1})"
                            )
                            attempt += 1
                            continue
                    log.error(f"[ANTIGRAVITY] 无其他支持模型 {model_name} 的凭证，返回 404")
                    return last_error_response

                if _is_retryable_status(status_code, DISABLE_ERROR_CODES):
                    log.warning(f"[ANTIGRAVITY] 非流式请求失败 (status={status_code}), 凭证: {current_file}, 响应: {error_text[:500] if error_text else '无'}")

                    # 解析冷却时间
                    cooldown_until = None
                    if (status_code == 429 or status_code == 503) and error_text:
                        try:
                            cooldown_until = await parse_and_log_cooldown(error_text)
                        except Exception:
                            pass

                    # 并行预热下一个凭证,不阻塞当前处理
                    if next_cred_task is None and attempt < max_retries:
                        next_cred_task = asyncio.create_task(
                                get_valid_credential(
                                    model_name=model_name,
                                    session_key=session_key,
                                    exclude_emails=excluded_emails,
                                )
                            )

                    # 记录错误并切换凭证
                    await record_api_call_error(current_file, status_code, cooldown_until, model_name=model_name,
                        error_message=error_text
                    )
                    # 本次上游调用产生一条日志（重试会再各记一条）
                    await _log_result(status_code, False, error_message=error_text[:500] or f"HTTP {status_code}")

                    # 检查是否应该重试
                    should_retry = await handle_error_with_retry(
                        status_code,
                        current_file,
                        retry_config["retry_enabled"],
                        attempt,
                        max_retries,
                        retry_interval,
                        allow_auto_ban=True,
                    )

                    if should_retry and attempt < max_retries:
                        need_retry = True
                    else:
                        # 不重试，直接返回原始错误
                        log.error(f"[ANTIGRAVITY] 达到最大重试次数或不应重试，返回原始错误")
                        return last_error_response
                else:
                    # 错误码不在禁用码当中，直接返回，无需重试
                    log.error(f"[ANTIGRAVITY] 非流式请求失败，非重试错误码 (status={status_code}), 凭证: {current_file}, 响应: {error_text[:500] if error_text else '无'}")
                    await record_api_call_error(current_file, status_code, None, model_name=model_name,
                        error_message=error_text
                    )
                    await _log_result(status_code, False, error_message=error_text[:500] or f"HTTP {status_code}")
                    return last_error_response

            # 统一处理重试
            if need_retry:
                log.info(f"[ANTIGRAVITY] 重试请求 (attempt {attempt + 2}/{max_retries + 1})...")

                switched, next_cred_task = await _switch_credential_for_retry(
                    next_cred_task=next_cred_task,
                    retry_interval=retry_interval,
                    refresh_credential_fast=refresh_credential_fast,
                    apply_cred_result=apply_cred_result,
                    log_prefix="[ANTIGRAVITY]",
                )
                if not switched:
                    # 换凭证失败时优先透传最后一次上游真实错误，避免把 403/429 掩盖成 500
                    log.error("[ANTIGRAVITY] 重试时无可用凭证或令牌")
                    if last_error_response is not None:
                        return last_error_response
                    return Response(
                        content=json.dumps({"error": "当前无可用凭证"}),
                        status_code=500,
                        media_type="application/json"
                    )
                attempt += 1
                continue  # 重试

        except Exception as e:
            log.error(f"[ANTIGRAVITY] 非流式请求异常: {e}, 凭证: {current_file}")
            if attempt < max_retries:
                log.info(f"[ANTIGRAVITY] 异常后重试 (attempt {attempt + 2}/{max_retries + 1})...")
                # 本次上游调用（异常）产生一条日志
                await _log_result(500, False, error_message=f"异常: {e}")
                await asyncio.sleep(retry_interval)
                attempt += 1
                continue
            else:
                # 所有重试都失败，返回最后一次的错误（如果有）或500错误
                log.error(f"[ANTIGRAVITY] 所有重试均失败，最后异常: {e}")
                await _log_result(500, False, error_message=f"异常: {e}")
                if last_error_response:
                    return last_error_response
                else:
                    return Response(
                        content=json.dumps({"error": f"非流式请求异常: {str(e)}"}),
                        status_code=500,
                        media_type="application/json"
                    )

    # 所有重试都失败（for循环正常结束）——每次上游调用均已各自记录日志，
    # 这里不额外记录，直接返回最后一次的原始错误
    log.error("[ANTIGRAVITY] 所有重试均失败")
    if last_error_response:
        return last_error_response
    else:
        return Response(
            content=json.dumps({"error": "所有重试均失败"}),
            status_code=500,
            media_type="application/json"
        )


# ==================== 模型和配额查询 ====================

# 模型列表白名单家族（名字包含即放行）
_MODEL_FAMILY_WHITELIST = ("claude", "gemini", "gpt", "argon")


def _is_listable_model(model_id: str) -> bool:
    """模型列表过滤：剔除 disabled 模型与白名单家族之外的杂牌模型"""
    lowered = (model_id or "").lower()
    if "disabled" in lowered:
        return False
    return any(family in lowered for family in _MODEL_FAMILY_WHITELIST)


def _extract_model_ids_from_raw(data: Dict[str, Any]) -> List[str]:
    """从上游 fetchAvailableModels 响应字典中提取并过滤模型 ID 列表（同时学习真实 model_enum）。"""
    model_ids: List[str] = []
    seen: Set[str] = set()
    raw_models = data.get("models") if isinstance(data, dict) else None
    if isinstance(raw_models, dict):
        # 缓存上游通告的真实 MODEL_* 枚举，供 labels.model_enum 使用
        _cache_model_enums(raw_models)

        for model_id, model_data in raw_models.items():
            if not _is_listable_model(model_id):
                continue
            if isinstance(model_data, dict) and (
                model_data.get("disabled") is True or model_data.get("isInternal") is True
            ):
                continue
            if model_id not in seen:
                seen.add(model_id)
                model_ids.append(model_id)

        # 添加额外的 claude-sonnet-4-6-thinking 模型
        if "claude-sonnet-4-6" in seen and "claude-sonnet-4-6-thinking" not in seen:
            seen.add("claude-sonnet-4-6-thinking")
            model_ids.append("claude-sonnet-4-6-thinking")

        # 添加额外的 claude-opus-4-6 模型
        if "claude-opus-4-6-thinking" in seen and "claude-opus-4-6" not in seen:
            seen.add("claude-opus-4-6")
            model_ids.append("claude-opus-4-6")

    return model_ids


async def fetch_credential_models(
    access_token: str,
    project_id: str = "",
) -> Optional[List[str]]:
    """
    获取单个凭证支持的模型 ID 列表（经过白名单过滤并补全衍生模型）。

    Returns:
        成功返回 List[str]，请求失败返回 None
    """
    if not access_token:
        return None

    headers = build_antigravity_headers(access_token, model_name="agent")
    clean_pid = normalize_project_id(project_id)
    payload: Dict[str, Any] = {"project": clean_pid} if clean_pid else {}
    try:
        response = await post_async(
            url=f"{await get_antigravity_api_url()}/v1internal:fetchAvailableModels",
            json=payload,
            headers=headers,
            timeout=20.0,
        )
        if response.status_code == 200:
            data = response.json()
            return _extract_model_ids_from_raw(data)
        log.warning(
            f"[ANTIGRAVITY] fetch_credential_models failed ({response.status_code}): "
            f"{response.text[:300]}"
        )
        return None
    except Exception as e:
        log.warning(f"[ANTIGRAVITY] fetch_credential_models exception: {e}")
        return None


async def refresh_credential_models(
    email: str,
    credential_data: Optional[Dict[str, Any]] = None,
) -> Optional[List[str]]:
    """
    刷新指定凭证支持的模型列表并持久化到数据库。

    Returns:
        成功返回更新后的模型 ID 列表，失败返回 None
    """
    if not email:
        return None
    database = await get_database()
    if credential_data is None:
        credential_data = await database.get_credential(email)
    if not credential_data:
        return None

    if await should_refresh_token(credential_data):
        refreshed = await refresh_token(credential_data, email)
        if not refreshed:
            return None
        credential_data = refreshed

    access_token = credential_data.get("access_token") or credential_data.get("token")
    if not access_token:
        return None

    project_id = await _ensure_credential_project_id(email, credential_data)
    models = await fetch_credential_models(
        access_token,
        project_id=project_id,
    )
    if models is not None:
        await update_credential_state(email, {"supported_models": models})
        log.info(f"[ANTIGRAVITY] 已更新凭证 {email} 支持的模型列表 ({len(models)} 个)")
    return models


async def _handle_model_not_found_for_credential(email: str, model_name: str) -> None:
    """
    当某凭证请求特定模型返回 404 时：
    1. 立即从该凭证的 supported_models 中剔除该模型（如果已有记录）
    2. 异步触发重新拉取该凭证的真实可用模型列表并落库
    """
    if not email:
        return
    try:
        database = await get_database()
        await database.remove_model_from_credential(email, model_name)
    except Exception as e:
        log.debug(f"[ANTIGRAVITY] 移除凭证模型失败 {email}: {e}")

    asyncio.create_task(refresh_credential_models(email))


async def fetch_available_models() -> List[Dict[str, Any]]:
    """
    获取所有可用凭证支持的模型并集，返回符合 OpenAI API 规范的格式。
    - 优先汇总数据库中所有启用凭证的 supported_models 并集；
    - 若存在尚未探测过模型列表的启用凭证，并发探测并写入数据库后再汇总；
    - 若数据库并集仍为空，回退到使用单个可用凭证实时请求。
    """
    database = await get_database()
    union_models, unprobed_emails = await database.get_enabled_credentials_models_info()

    # 对尚未探测过模型列表的启用凭证进行并发探测（限制并发避免瞬时突发过多请求）
    if unprobed_emails:
        sem = asyncio.Semaphore(5)

        async def _probe_one(target_email: str) -> Optional[List[str]]:
            async with sem:
                return await refresh_credential_models(target_email)

        probe_Targets = unprobed_emails[:20]  # 单次最多探测 20 个未初始化凭证，防止阻塞过久
        await asyncio.gather(*(_probe_one(e) for e in probe_Targets), return_exceptions=True)
        union_models, _ = await database.get_enabled_credentials_models_info()

    # 若仍为空（如所有凭证首次请求均失败），兜底用单个有效凭证请求一次
    if not union_models:
        cred_result = await get_valid_credential()
        if not cred_result:
            log.error("[ANTIGRAVITY] No valid credentials available for fetching models")
            return []

        current_file, credential_data = cred_result
        models = await refresh_credential_models(current_file, credential_data)
        if models:
            union_models = models
        else:
            return []

    current_timestamp = int(datetime.now(timezone.utc).timestamp())
    model_list = [
        model_to_dict(
            Model(
                id=model_id,
                object="model",
                created=current_timestamp,
                owned_by="google",
            )
        )
        for model_id in union_models
    ]

    log.info(f"[ANTIGRAVITY] Fetched {len(model_list)} available models (union across credentials)")
    return model_list


def _safe_remaining_fraction(value: Any) -> float:
    """安全解析 remainingFraction（0.0 ~ 1.0）。"""
    if value is None:
        return 0.0
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, num))


def _classify_quota_window(
    window: str,
    bucket_id: str = "",
    display_name: str = "",
    reset_time: str = "",
) -> str:
    """规范化配额窗口类型，统一识别 5h（5小时）与 weekly（周限额）。"""
    combined = f"{window or ''} {bucket_id or ''} {display_name or ''}".lower()
    if any(k in combined for k in ("5h", "five", "pt5", "5-hour", "5 hour", "session")):
        return "5h"
    if any(k in combined for k in ("week", "7d", "p7d")):
        return "weekly"

    if reset_time:
        try:
            reset_dt = datetime.fromisoformat(reset_time.replace("Z", "+00:00"))
            delta_hours = (reset_dt - datetime.now(timezone.utc)).total_seconds() / 3600.0
            if -1.0 <= delta_hours <= 12.0:
                return "5h"
            if delta_hours > 24.0:
                return "weekly"
        except Exception:
            pass

    return (window or "").strip()


def _normalize_quota_groups(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """从 retrieveUserQuotaSummary 响应中提取并规范化分组与配额桶。"""
    raw_groups = data.get("groups")
    if not raw_groups and isinstance(data.get("response"), dict):
        raw_groups = data["response"].get("groups")

    quota_groups: List[Dict[str, Any]] = []
    if isinstance(raw_groups, list) and raw_groups:
        for g in raw_groups:
            if not isinstance(g, dict):
                continue
            buckets = []
            for b in g.get("buckets") or []:
                if not isinstance(b, dict):
                    continue
                bucket_id = b.get("bucketId", "")
                display_name = b.get("displayName", "")
                reset_time = b.get("resetTime", "")
                raw_window = b.get("window", "")
                normalized_window = _classify_quota_window(
                    raw_window, bucket_id, display_name, reset_time
                )
                buckets.append({
                    "bucketId": bucket_id,
                    "displayName": display_name,
                    "window": normalized_window or raw_window,
                    "resetTime": reset_time,
                    "remainingFraction": _safe_remaining_fraction(b.get("remainingFraction")),
                    "description": b.get("description"),
                })
            quota_groups.append({
                "displayName": g.get("displayName", ""),
                "description": g.get("description"),
                "buckets": buckets,
            })
        return quota_groups

    # 兼容顶层直接返回 buckets 数组的形态
    raw_buckets = data.get("buckets")
    if not raw_buckets and isinstance(data.get("response"), dict):
        raw_buckets = data["response"].get("buckets")
    if isinstance(raw_buckets, list) and raw_buckets:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for b in raw_buckets:
            if not isinstance(b, dict):
                continue
            bucket_id = b.get("bucketId", "")
            display_name = b.get("displayName", "")
            reset_time = b.get("resetTime", "")
            raw_window = b.get("window", "")
            normalized_window = _classify_quota_window(
                raw_window, bucket_id, display_name, reset_time
            )
            hint = f"{bucket_id} {display_name}".lower()
            if any(k in hint for k in ("claude", "gpt", "3p")):
                group_name = "Claude and GPT models"
            elif "gemini" in hint:
                group_name = "Gemini models"
            else:
                group_name = "Other"
            grouped.setdefault(group_name, []).append({
                "bucketId": bucket_id,
                "displayName": display_name,
                "window": normalized_window or raw_window,
                "resetTime": reset_time,
                "remainingFraction": _safe_remaining_fraction(b.get("remainingFraction")),
                "description": b.get("description"),
            })
        for group_name, buckets in grouped.items():
            quota_groups.append({
                "displayName": group_name,
                "description": None,
                "buckets": buckets,
            })

    return quota_groups


async def _fetch_5h_buckets_from_models(
    access_token: str,
    project_id: str = "",
) -> Dict[str, Dict[str, Any]]:
    """
    兜底查询 fetchAvailableModels 的模型级 quotaInfo，提取 5 小时短周期窗口额度。
    仅当 retrieveUserQuotaSummary 未返回 5h 桶时调用，避免额外请求开销。
    """
    headers = build_antigravity_headers(access_token, model_name="agent")
    clean_pid = normalize_project_id(project_id)
    req_payload: Dict[str, Any] = {"project": clean_pid} if clean_pid else {}
    try:
        response = await post_async(
            url=f"{await get_antigravity_api_url()}/v1internal:fetchAvailableModels",
            json=req_payload,
            headers=headers,
            timeout=15.0,
        )
        if response.status_code != 200:
            log.debug(
                f"[ANTIGRAVITY QUOTA] 5h 兜底查询 fetchAvailableModels 失败: {response.status_code}"
            )
            return {}

        data = response.json()
        raw_models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(raw_models, dict):
            return {}
        _cache_model_enums(raw_models)

        now = datetime.now(timezone.utc)
        candidates: Dict[str, Dict[str, Any]] = {}

        def _update_candidate(key: str, remaining: float, reset_time_raw: str) -> None:
            existing = candidates.get(key)
            if (
                existing is None
                or remaining < existing["remainingFraction"]
                or (
                    remaining == existing["remainingFraction"]
                    and reset_time_raw
                    and (not existing["resetTime"] or reset_time_raw < existing["resetTime"])
                )
            ):
                candidates[key] = {
                    "bucketId": f"{key}-5h-models",
                    "displayName": "5-hour",
                    "window": "5h",
                    "resetTime": reset_time_raw,
                    "remainingFraction": remaining,
                    "description": "from fetchAvailableModels",
                }

        for model_id, model_data in raw_models.items():
            if not isinstance(model_data, dict) or not _is_listable_model(model_id):
                continue
            quota = model_data.get("quotaInfo")
            if not isinstance(quota, dict):
                continue
            reset_time_raw = quota.get("resetTime", "")
            if not reset_time_raw:
                continue
            try:
                reset_dt = datetime.fromisoformat(reset_time_raw.replace("Z", "+00:00"))
                delta_hours = (reset_dt - now).total_seconds() / 3600.0
            except Exception:
                continue
            # 仅收录短周期（<= 12 小时重置）的 5h 窗口，避免把免费号 7 天周限额误判为 5h
            if not (-1.0 <= delta_hours <= 12.0):
                continue

            remaining = _safe_remaining_fraction(quota.get("remainingFraction"))
            lower_id = model_id.lower()
            if "claude" in lower_id or "gpt" in lower_id:
                _update_candidate("claude", remaining, reset_time_raw)
            elif "gemini" in lower_id and "image" not in lower_id:
                _update_candidate("gemini", remaining, reset_time_raw)
                if "pro" in lower_id:
                    _update_candidate("gemini_pro", remaining, reset_time_raw)
                elif "flash" in lower_id:
                    _update_candidate("gemini_flash", remaining, reset_time_raw)

        return candidates
    except Exception as e:
        log.debug(f"[ANTIGRAVITY QUOTA] 5h 兜底查询异常: {e}")
        return {}


async def fetch_quota_info(access_token: str, project_id: str = "") -> Dict[str, Any]:
    """
    获取指定凭证的额度信息（使用 retrieveUserQuotaSummary 获取 weekly+5h 分组配额，
    若上游未返回 5h 窗口则自动尝试从 fetchAvailableModels 补齐短周期额度）

    Args:
        access_token: Antigravity 访问令牌
        project_id: 凭证对应的项目 ID

    Returns:
        包含额度信息的字典，格式为：
        {
            "success": True/False,
            "models": {
                "bucket_id": {
                    "remaining": 0.95,
                    "resetTime": "12-20 10:30",
                    "resetTimeRaw": "2025-12-20T02:30:00Z",
                    "resetDays": 5,
                    "window": "weekly",
                    "group": "gemini 3 pro"
                }
            },
            "minResetDays": 5,
            "accountTier": "pro"/"normal",
            "isPro": True/False,
            "quotaGroups": [...],
            "source": "retrieveUserQuotaSummary",
            "error": "错误信息" (仅在失败时)
        }
    """

    headers = build_antigravity_headers(access_token, model_name="agent")

    url = f"{await get_antigravity_api_url()}/v1internal:retrieveUserQuotaSummary"
    clean_project_id = normalize_project_id(project_id)
    payload: Dict[str, Any] = {}
    if clean_project_id:
        payload["project"] = clean_project_id

    log.info(f"[ANTIGRAVITY QUOTA] fetch_quota_info: project={clean_project_id}, url={url}")

    try:
        response = await post_async(
            url=url,
            json=payload,
            headers=headers,
            timeout=30.0
        )

        if response.status_code != 200:
            error_text = response.text[:500]
            log.error(f"[ANTIGRAVITY QUOTA] fetch_quota_info 失败: {response.status_code} - {error_text}")
            return {"success": False, "error": f"API返回错误: {response.status_code} - {error_text}"}

        data = response.json()
        log.debug(f"[ANTIGRAVITY QUOTA] Raw response: {json.dumps(data, ensure_ascii=False)[:500]}")

        # 解析分组配额（weekly + 5h 双窗口）
        quota_groups = _normalize_quota_groups(data)

        # 若 retrieveUserQuotaSummary 未返回 5h 桶，兜底从 fetchAvailableModels 补齐 5h 额度
        has_5h_bucket = any(
            bucket.get("window") == "5h"
            for group in quota_groups
            for bucket in group.get("buckets", [])
        )
        source = "retrieveUserQuotaSummary"
        if not has_5h_bucket:
            fallback_5h = await _fetch_5h_buckets_from_models(access_token, clean_project_id)
            if fallback_5h:
                merged_any = False
                if quota_groups:
                    for group in quota_groups:
                        gname = (group.get("displayName") or "").lower()
                        matched_bucket = None
                        if "claude" in gname or "gpt" in gname:
                            matched_bucket = fallback_5h.get("claude")
                        elif "gemini" in gname:
                            if "flash" in gname:
                                matched_bucket = (
                                    fallback_5h.get("gemini_flash") or fallback_5h.get("gemini")
                                )
                            elif "pro" in gname:
                                matched_bucket = (
                                    fallback_5h.get("gemini_pro") or fallback_5h.get("gemini")
                                )
                            else:
                                matched_bucket = fallback_5h.get("gemini")
                        if matched_bucket:
                            group.setdefault("buckets", []).insert(0, dict(matched_bucket))
                            merged_any = True
                else:
                    if "gemini" in fallback_5h:
                        quota_groups.append({
                            "displayName": "Gemini models",
                            "description": None,
                            "buckets": [dict(fallback_5h["gemini"])],
                        })
                        merged_any = True
                    if "claude" in fallback_5h:
                        quota_groups.append({
                            "displayName": "Claude and GPT models",
                            "description": None,
                            "buckets": [dict(fallback_5h["claude"])],
                        })
                        merged_any = True
                if merged_any:
                    source = "retrieveUserQuotaSummary+fetchAvailableModels"

        # 从分组配额中推断账号类型和重置天数
        min_reset_days = None
        for group in quota_groups:
            for bucket in group.get("buckets", []):
                reset_time = bucket.get("resetTime", "")
                if reset_time:
                    try:
                        reset_dt = datetime.fromisoformat(reset_time.replace('Z', '+00:00'))
                        now = datetime.now(timezone.utc)
                        delta = reset_dt - now
                        reset_days = max(0, delta.days)
                        if min_reset_days is None or reset_days < min_reset_days:
                            min_reset_days = reset_days
                    except Exception:
                        pass

        # 判断账号类型: 存在 5h 窗口或最短重置周期 <= 1 天视为 Pro
        has_5h_after_merge = any(
            bucket.get("window") == "5h"
            for group in quota_groups
            for bucket in group.get("buckets", [])
        )
        is_pro = has_5h_after_merge or (min_reset_days is not None and min_reset_days <= 1)
        account_tier = "pro" if is_pro else "normal"

        # 构建配额映射（从分组数据展开，兼容旧格式）
        quota_info: Dict[str, Dict[str, Any]] = {}
        for group in quota_groups:
            group_name = group.get("displayName", "").lower()
            for bucket in group.get("buckets", []):
                bucket_id = bucket.get("bucketId", "")
                remaining = bucket.get("remainingFraction", 0)
                reset_time = bucket.get("resetTime", "")
                window = bucket.get("window", "")
                bucket_key = bucket_id or f"{group_name or 'group'}:{window or 'quota'}"

                # 转换为北京时间
                reset_time_beijing = 'N/A'
                reset_days = None
                if reset_time:
                    try:
                        utc_date = datetime.fromisoformat(reset_time.replace('Z', '+00:00'))
                        # 转换为北京时间 (UTC+8)
                        beijing_date = utc_date + timedelta(hours=8)
                        reset_time_beijing = beijing_date.strftime('%m-%d %H:%M')
                        now = datetime.now(timezone.utc)
                        delta = utc_date - now
                        reset_days = max(0, delta.days)
                    except Exception as e:
                        log.warning(f"[ANTIGRAVITY QUOTA] Failed to parse reset time: {e}")

                quota_info[bucket_key] = {
                    "remaining": remaining,
                    "resetTime": reset_time_beijing,
                    "resetTimeRaw": reset_time,
                    "resetDays": reset_days,
                    "window": window,
                    "group": group_name,
                }

        group_summary = ", ".join(
            f"{g.get('displayName') or 'group'}["
            + ", ".join(
                f"{b.get('window') or 'unknown'}={round((b.get('remainingFraction') or 0) * 100, 1)}%"
                for b in g.get("buckets", [])
            )
            + "]"
            for g in quota_groups
        )
        log.info(
            f"[ANTIGRAVITY QUOTA] 解析到 {len(quota_groups)} 个分组, "
            f"{len(quota_info)} 个配额桶, tier={account_tier}, source={source}: {group_summary}"
        )
        return {
            "success": True,
            "models": quota_info,
            "minResetDays": min_reset_days,
            "accountTier": account_tier,
            "isPro": is_pro,
            "quotaGroups": quota_groups,
            "source": source,
        }
    except Exception as e:
        log.error(f"[ANTIGRAVITY QUOTA] Failed to fetch quota: {e}")
        log.error(f"[ANTIGRAVITY QUOTA] Traceback: {traceback.format_exc()}")
        return {
            "success": False,
            "error": str(e)
        }