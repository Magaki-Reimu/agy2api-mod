"""
Google OAuth2 认证模块
"""

import asyncio
import base64
import hashlib
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlparse

import jwt

from config import (
    get_googleapis_proxy_url,
    get_oauth_proxy_url,
    normalize_antigravity_api_url,
)
from log import log

from src.httpx_client import get_async, post_async
from src.utils import (
    ANTIGRAVITY_CLIENT_ID,
    ANTIGRAVITY_CLIENT_SECRET,
    ANTIGRAVITY_USER_AGENT,
)

# 本地工作区占位符 / 非真实上游 project_id 集合（不可发往上游或视为有效 project_id）
# 严格对齐 CLIProxyAPI v8.1.18 IsLocalAntigravityProjectID：仅拦截这 3 个本地占位符；
# aicode-consumers 是 Google loadCodeAssist/onboardUser 对 Workspace / 共享托管账号真实下发的
# cloudaicompanionProject，必须放行。
_PLACEHOLDER_PROJECT_IDS = frozenset({
    "outside-of-project",
    "default-cli-project",
    "agy-sobi-project",
})

_ONBOARD_POLL_INTERVAL_SECONDS = 1.0
_ONBOARD_MAX_POLL_ATTEMPTS = 30
_ONBOARD_OPERATION_TIMEOUT_SECONDS = 30.0
_LOAD_CODE_ASSIST_MODE_FULL = "FULL_ELIGIBILITY_CHECK"


def normalize_project_id(raw: Any) -> str:
    """规范化 GCP project_id：支持字符串或 {"id": "..."} 对象，剔除 projects/ 前缀与无效占位符。"""
    if isinstance(raw, dict):
        raw = raw.get("id")
    if not isinstance(raw, str):
        return ""
    value = raw.strip()
    if not value:
        return ""
    if value.lower().startswith("projects/"):
        value = value[len("projects/"):].strip()
    if not value or value.lower() in _PLACEHOLDER_PROJECT_IDS:
        return ""
    if any(ch == "/" or ch.isspace() or ord(ch) < 32 for ch in value):
        return ""
    return value


def is_valid_project_id(raw: Any) -> bool:
    """判断 project_id 是否为真实有效的 GCP project_id（非空且非占位符）。"""
    return bool(normalize_project_id(raw))


def map_subscription_tier(raw_tier: Any) -> Optional[str]:
    """将 loadCodeAssist 或 CPA 凭证中的 raw tier（如 g1-pro-tier/free-tier）映射为统一 tier（free/pro/ultra）。"""
    if not isinstance(raw_tier, str):
        return None
    lowered = raw_tier.strip().lower()
    if not lowered:
        return None
    if "ultra" in lowered:
        return "ultra"
    if "pro" in lowered:
        return "pro"
    if "free" in lowered:
        return "free"
    return "free"


class TokenError(Exception):
    """Token相关错误"""

    pass


class Credentials:
    """凭证类"""

    def __init__(
        self,
        access_token: str,
        refresh_token: str = None,
        client_id: str = None,
        client_secret: str = None,
        expires_at: datetime = None,
        project_id: str = None,
    ):
        self.access_token = access_token
        self.refresh_token = refresh_token
        self.client_id = client_id
        self.client_secret = client_secret
        self.expires_at = expires_at
        self.project_id = project_id

        # 反代配置将在使用时异步获取
        self.oauth_base_url = None
        self.token_endpoint = None

    def is_expired(self) -> bool:
        """检查token是否过期"""
        if not self.expires_at:
            return True

        # 提前3分钟认为过期
        buffer = timedelta(minutes=3)
        return (self.expires_at - buffer) <= datetime.now(timezone.utc)

    async def refresh_if_needed(self) -> bool:
        """如果需要则刷新token"""
        if not self.is_expired():
            return False

        if not self.refresh_token:
            raise TokenError("需要刷新令牌但未提供")

        await self.refresh()
        return True

    async def refresh(self):
        """刷新访问令牌"""
        if not self.refresh_token:
            raise TokenError("无刷新令牌")

        data = {
            "client_id": self.client_id or ANTIGRAVITY_CLIENT_ID,
            "client_secret": self.client_secret or ANTIGRAVITY_CLIENT_SECRET,
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        }

        try:
            oauth_base_url = await get_oauth_proxy_url()
            token_url = f"{oauth_base_url.rstrip('/')}/token"
            response = await post_async(
                token_url,
                data=data,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            response.raise_for_status()

            token_data = response.json()
            self.access_token = token_data["access_token"]

            if "expires_in" in token_data:
                expires_in = int(token_data["expires_in"])
                current_utc = datetime.now(timezone.utc)
                self.expires_at = current_utc + timedelta(seconds=expires_in)
                log.debug(
                    f"Token刷新: 当前UTC时间={current_utc.isoformat()}, "
                    f"有效期={expires_in}秒, "
                    f"过期时间={self.expires_at.isoformat()}"
                )

            if "refresh_token" in token_data:
                self.refresh_token = token_data["refresh_token"]

            log.debug(f"Token刷新成功，过期时间: {self.expires_at}")

        except Exception as e:
            error_msg = str(e)
            status_code = None
            if hasattr(e, 'response') and hasattr(e.response, 'status_code'):
                status_code = e.response.status_code
                error_msg = f"Token刷新失败 (HTTP {status_code}): {error_msg}"
            else:
                error_msg = f"Token刷新失败: {error_msg}"

            log.error(error_msg)
            token_error = TokenError(error_msg)
            token_error.status_code = status_code
            raise token_error

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Credentials":
        """从字典创建凭证"""
        # 处理过期时间（兼容 gcli2api 的 expiry 与 CLIProxyAPI 的 expired）
        expires_at = None
        expiry_str = data.get("expiry") or data.get("expired")
        if expiry_str:
            try:
                if isinstance(expiry_str, str):
                    normalized_expiry = (
                        f"{expiry_str[:-1]}+00:00"
                        if expiry_str.endswith("Z")
                        else expiry_str
                    )
                    parsed_dt = datetime.fromisoformat(normalized_expiry)
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                    expires_at = parsed_dt
            except ValueError:
                log.warning(f"无法解析过期时间: {expiry_str}")

        return cls(
            access_token=data.get("token") or data.get("access_token", ""),
            refresh_token=data.get("refresh_token"),
            client_id=data.get("client_id"),
            client_secret=data.get("client_secret"),
            expires_at=expires_at,
            project_id=data.get("project_id"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """转为字典"""
        result = {
            "access_token": self.access_token,
            "refresh_token": self.refresh_token,
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "project_id": self.project_id,
        }

        if self.expires_at:
            result["expiry"] = self.expires_at.isoformat()

        return result


class Flow:
    """OAuth流程类（支持 v2 端点与 RFC 7636 PKCE S256）"""

    def __init__(
        self, client_id: str, client_secret: str, scopes: List[str], redirect_uri: str = None
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.scopes = scopes
        self.redirect_uri = redirect_uri

        # 反代配置将在使用时异步获取
        self.oauth_base_url = None
        self.token_endpoint = None
        self.auth_endpoint = "https://accounts.google.com/o/oauth2/v2/auth"

        # 生成 PKCE S256 verifier / challenge（对齐 CLIProxyAPI v8.1.18）
        verifier_bytes = secrets.token_bytes(64)
        self.code_verifier = base64.urlsafe_b64encode(verifier_bytes).rstrip(b"=").decode("ascii")
        digest = hashlib.sha256(self.code_verifier.encode("ascii")).digest()
        self.code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

        self.credentials: Optional[Credentials] = None

    def get_auth_url(self, state: str = None, **kwargs) -> str:
        """生成授权URL"""
        params = {
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": " ".join(self.scopes),
            "response_type": "code",
            "access_type": "offline",
            "prompt": "consent",
            "code_challenge": self.code_challenge,
            "code_challenge_method": "S256",
        }

        if state:
            params["state"] = state

        params.update(kwargs)
        return f"{self.auth_endpoint}?{urlencode(params)}"

    async def exchange_code(self, code: str) -> Credentials:
        """用授权码换取token"""
        data = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "redirect_uri": self.redirect_uri,
            "code": code,
            "grant_type": "authorization_code",
        }
        if self.code_verifier:
            data["code_verifier"] = self.code_verifier

        try:
            oauth_base_url = await get_oauth_proxy_url()
            token_url = f"{oauth_base_url.rstrip('/')}/token"
            response = await post_async(
                token_url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            response.raise_for_status()

            token_data = response.json()

            # 计算过期时间
            expires_at = None
            if "expires_in" in token_data:
                expires_in = int(token_data["expires_in"])
                expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)

            # 创建凭证对象
            self.credentials = Credentials(
                access_token=token_data["access_token"],
                refresh_token=token_data.get("refresh_token"),
                client_id=self.client_id,
                client_secret=self.client_secret,
                expires_at=expires_at,
            )

            return self.credentials

        except Exception as e:
            error_msg = f"获取token失败: {str(e)}"
            log.error(error_msg)
            raise TokenError(error_msg)


class ServiceAccount:
    """Service Account类"""

    def __init__(
        self, email: str, private_key: str, project_id: str = None, scopes: List[str] = None
    ):
        self.email = email
        self.private_key = private_key
        self.project_id = project_id
        self.scopes = scopes or []

        # 反代配置将在使用时异步获取
        self.oauth_base_url = None
        self.token_endpoint = None

        self.access_token: Optional[str] = None
        self.expires_at: Optional[datetime] = None

    def is_expired(self) -> bool:
        """检查token是否过期"""
        if not self.expires_at:
            return True

        buffer = timedelta(minutes=3)
        return (self.expires_at - buffer) <= datetime.now(timezone.utc)

    def create_jwt(self) -> str:
        """创建JWT令牌"""
        now = int(time.time())

        payload = {
            "iss": self.email,
            "scope": " ".join(self.scopes) if self.scopes else "",
            "aud": self.token_endpoint,
            "exp": now + 3600,
            "iat": now,
        }

        return jwt.encode(payload, self.private_key, algorithm="RS256")

    async def get_access_token(self) -> str:
        """获取访问令牌"""
        if not self.is_expired() and self.access_token:
            return self.access_token

        assertion = self.create_jwt()

        data = {"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": assertion}

        try:
            oauth_base_url = await get_oauth_proxy_url()
            token_url = f"{oauth_base_url.rstrip('/')}/token"
            response = await post_async(
                token_url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"}
            )
            response.raise_for_status()

            token_data = response.json()
            self.access_token = token_data["access_token"]

            if "expires_in" in token_data:
                expires_in = int(token_data["expires_in"])
                self.expires_at = datetime.now(timezone.utc) + timedelta(seconds=expires_in)

            return self.access_token

        except Exception as e:
            error_msg = f"Service Account获取token失败: {str(e)}"
            log.error(error_msg)
            raise TokenError(error_msg)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], scopes: List[str] = None) -> "ServiceAccount":
        """从字典创建Service Account凭证"""
        return cls(
            email=data["client_email"],
            private_key=data["private_key"],
            project_id=data.get("project_id"),
            scopes=scopes,
        )


# 工具函数
async def get_user_info(credentials: Credentials) -> Optional[Dict[str, Any]]:
    """获取用户信息"""
    await credentials.refresh_if_needed()

    try:
        googleapis_base_url = await get_googleapis_proxy_url()
        userinfo_url = f"{googleapis_base_url.rstrip('/')}/oauth2/v2/userinfo?alt=json"
        response = await get_async(
            userinfo_url,
            headers={
                "Authorization": f"Bearer {credentials.access_token}",
                "User-Agent": ANTIGRAVITY_USER_AGENT,
            },
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        log.error(f"获取用户信息失败: {e}")
        return None


async def get_user_email(credentials: Credentials) -> Optional[str]:
    """获取用户邮箱地址"""
    try:
        # 确保凭证有效
        await credentials.refresh_if_needed()

        # 调用Google userinfo API获取邮箱
        user_info = await get_user_info(credentials)
        if user_info:
            email = user_info.get("email")
            if email:
                log.info(f"成功获取邮箱地址: {email}")
                return email
            else:
                log.warning(f"userinfo响应中没有邮箱信息: {user_info}")
                return None
        else:
            log.warning("获取用户信息失败")
            return None

    except Exception as e:
        log.error(f"获取用户邮箱失败: {e}")
        return None


async def fetch_user_email_from_file(cred_data: Dict[str, Any]) -> Optional[str]:
    """从凭证数据获取用户邮箱地址（支持统一存储）"""
    try:
        # 直接从凭证数据创建凭证对象
        credentials = Credentials.from_dict(cred_data)
        if not credentials or not credentials.access_token:
            log.warning("无法从凭证数据创建凭证对象或获取访问令牌")
            return None

        # 获取邮箱
        return await get_user_email(credentials)

    except Exception as e:
        log.error(f"从凭证数据获取用户邮箱失败: {e}")
        return None


async def validate_token(token: str) -> Optional[Dict[str, Any]]:
    """验证访问令牌"""
    try:
        oauth_base_url = await get_oauth_proxy_url()
        tokeninfo_url = f"{oauth_base_url.rstrip('/')}/tokeninfo?access_token={token}"

        response = await get_async(tokeninfo_url)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        log.error(f"验证令牌失败: {e}")
        return None


def _extract_cloudaicompanion_project(data: Any) -> str:
    """从 loadCodeAssist / onboardUser 响应中提取并规范化 cloudaicompanionProject。"""
    if not isinstance(data, dict):
        return ""
    for key in ("cloudaicompanionProject", "cloudaicompanion_project", "projectId", "project"):
        pid = normalize_project_id(data.get(key))
        if pid:
            return pid
    return ""


def _extract_tier_id(data: Any, *keys: str) -> Optional[str]:
    """从响应中提取 paidTier / currentTier 的 id 字段。"""
    if not isinstance(data, dict):
        return None
    for key in keys:
        tier_obj = data.get(key)
        if isinstance(tier_obj, dict):
            raw_id = tier_obj.get("id")
            if isinstance(raw_id, str) and raw_id.strip():
                return raw_id.strip()
    return None


def _resolve_onboard_tier_id(load_resp: Dict[str, Any]) -> str:
    """确定 onboardUser 所使用的 tierId（对齐 CLIProxyAPI defaultAntigravityTierID）。"""
    paid_id = _extract_tier_id(load_resp, "paidTier", "paid_tier")
    if paid_id:
        return paid_id
    for key in ("allowedTiers", "allowed_tiers"):
        tiers = load_resp.get(key)
        if isinstance(tiers, list):
            for tier in tiers:
                if not isinstance(tier, dict):
                    continue
                if tier.get("isDefault") is True or tier.get("is_default") is True:
                    tid = tier.get("id")
                    if isinstance(tid, str) and tid.strip():
                        return tid.strip()
    current_id = _extract_tier_id(load_resp, "currentTier", "current_tier")
    if current_id:
        return current_id
    return "free-tier"


def _validate_dynamic_google_endpoint(raw: Any) -> str:
    """验证 loadCodeAssist 返回的动态 endpointUrl，仅放行可信的非沙盒 *.googleapis.com HTTPS 域名。"""
    if not isinstance(raw, str):
        return ""
    trimmed = raw.strip().rstrip("/")
    if not trimmed or any(c in trimmed for c in " \t\r\n?#"):
        return ""
    parsed = urlparse(trimmed)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return ""
    if parsed.path or parsed.query or parsed.fragment or parsed.username:
        return ""
    host = parsed.hostname.lower()
    if host.endswith(".sandbox.googleapis.com"):
        return ""
    if host != "googleapis.com" and not host.endswith(".googleapis.com"):
        return ""
    return f"https://{host}"


def _extract_in_band_rpc_error(data: Any) -> Optional[str]:
    """检查 HTTP 200 响应体中的 Google in-band RPC error 对象。"""
    if not isinstance(data, dict):
        return None
    err_obj = data.get("error")
    if not err_obj and isinstance(data.get("response"), dict):
        err_obj = data["response"].get("error")
    if isinstance(err_obj, dict) and any(v not in (None, "", 0, [], {}) for v in err_obj.values()):
        code = err_obj.get("code", "")
        status = err_obj.get("status", "")
        message = err_obj.get("message", "")
        return f"code={code}, status={status}, {message}".strip(", ")
    if isinstance(err_obj, str) and err_obj.strip():
        return err_obj.strip()
    return None


def _build_onboard_lro_poll_url(base_url: str, raw_op_name: Any) -> Optional[str]:
    """根据 onboardUser 返回的 LRO operation.name 构建合法轮询 URL。"""
    if not isinstance(raw_op_name, str):
        return None
    op_name = raw_op_name.strip().lstrip("/")
    if not op_name or len(op_name) > 512:
        return None
    if "://" in op_name or any(ch in op_name for ch in "?#\\@%") or any(ch.isspace() or ord(ch) < 32 for ch in op_name):
        return None
    if op_name.startswith("v1internal/"):
        op_name = op_name[len("v1internal/"):]
    if not op_name or op_name == "v1internal" or op_name.startswith("v1internal/"):
        return None
    if any(seg in ("", ".", "..") for seg in op_name.split("/")):
        return None
    return f"{base_url.rstrip('/')}/v1internal/{op_name}"


async def _do_load_code_assist(
    api_base_url: str,
    headers: Dict[str, str],
    cloudaicompanion_project: str = "",
) -> Dict[str, Any]:
    """调用 POST /v1internal:loadCodeAssist（带 FULL_ELIGIBILITY_CHECK，对齐 Hub 2.36.0）。"""
    request_url = f"{api_base_url.rstrip('/')}/v1internal:loadCodeAssist"
    request_body: Dict[str, Any] = {
        "metadata": {
            "ideType": "ANTIGRAVITY",
        },
        "mode": _LOAD_CODE_ASSIST_MODE_FULL,
    }
    normalized_project = normalize_project_id(cloudaicompanion_project)
    if normalized_project:
        request_body["cloudaicompanionProject"] = normalized_project

    log.debug(f"[loadCodeAssist] Fetching from: {request_url} (project={normalized_project or 'none'})")
    response = await post_async(
        request_url,
        json=request_body,
        headers=headers,
        timeout=30.0,
    )
    log.debug(f"[loadCodeAssist] Response status: {response.status_code}")

    if response.status_code < 200 or response.status_code >= 300:
        log.warning(f"[loadCodeAssist] Failed: HTTP {response.status_code}")
        log.warning(f"[loadCodeAssist] Response body: {response.text[:500]}")
        raise Exception(f"HTTP {response.status_code}: {response.text[:200]}")

    data = response.json()
    rpc_err = _extract_in_band_rpc_error(data)
    if rpc_err:
        raise Exception(f"loadCodeAssist in-band RPC error: {rpc_err}")
    if not isinstance(data, dict):
        raise Exception("loadCodeAssist returned non-object JSON")
    return data


async def _onboard_user(
    api_base_url: str,
    headers: Dict[str, str],
    tier_id: str,
    dynamic_endpoint: str = "",
) -> Optional[str]:
    """
    通过 POST /v1internal:onboardUser + LRO 轮询激活新账号并获取真实 cloudaicompanionProject。
    对齐 CLIProxyAPI v8.1.18 (Hub 2.36.0 OnboardUser)。
    """
    request_body = {
        "tierId": tier_id or "free-tier",
        "metadata": {
            "ideType": "ANTIGRAVITY",
        },
    }
    base_candidates: List[str] = []
    if dynamic_endpoint and dynamic_endpoint != api_base_url.rstrip("/"):
        base_candidates.append(dynamic_endpoint)
    base_candidates.append(api_base_url.rstrip("/"))

    deadline = time.monotonic() + _ONBOARD_OPERATION_TIMEOUT_SECONDS
    get_headers = {k: v for k, v in headers.items() if k.lower() != "content-type"}

    for idx, base_url in enumerate(base_candidates):
        onboard_url = f"{base_url}/v1internal:onboardUser"
        remaining = max(1.0, deadline - time.monotonic())
        log.info(f"[onboardUser] 尝试激活账号获取 project_id: url={onboard_url}, tier={tier_id}")

        resp = await post_async(
            onboard_url,
            json=request_body,
            headers=headers,
            timeout=min(30.0, remaining),
        )
        if resp.status_code in (404, 405, 501) and idx < len(base_candidates) - 1:
            log.warning(f"[onboardUser] 动态端点 {base_url} 不支持 (HTTP {resp.status_code})，回退到默认端点")
            continue
        if resp.status_code != 200:
            log.warning(f"[onboardUser] Failed: HTTP {resp.status_code}, body={resp.text[:300]}")
            return None

        data = resp.json()
        rpc_err = _extract_in_band_rpc_error(data)
        if rpc_err:
            log.warning(f"[onboardUser] in-band RPC error: {rpc_err}")
            return None

        if isinstance(data, dict) and data.get("done") is True:
            pid = _extract_cloudaicompanion_project(data.get("response"))
            if pid:
                log.info(f"[onboardUser] 立即完成，获取到 project_id: {pid}")
                return pid
            log.warning("[onboardUser] done=True 但未返回 cloudaicompanionProject")
            return None

        poll_url = _build_onboard_lro_poll_url(base_url, data.get("name") if isinstance(data, dict) else None)
        if not poll_url:
            log.warning(f"[onboardUser] 未返回有效 LRO operation name: {str(data)[:200]}")
            return None

        for attempt in range(1, _ONBOARD_MAX_POLL_ATTEMPTS + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                log.warning("[onboardUser] LRO 轮询超时")
                return None
            await asyncio.sleep(min(_ONBOARD_POLL_INTERVAL_SECONDS, remaining))
            poll_resp = await get_async(
                poll_url,
                headers=get_headers,
                timeout=min(15.0, max(1.0, deadline - time.monotonic())),
            )
            if poll_resp.status_code != 200:
                log.warning(f"[onboardUser] LRO 轮询失败 (attempt={attempt}, HTTP {poll_resp.status_code})")
                return None
            poll_data = poll_resp.json()
            poll_rpc_err = _extract_in_band_rpc_error(poll_data)
            if poll_rpc_err:
                log.warning(f"[onboardUser] LRO in-band RPC error: {poll_rpc_err}")
                return None
            if isinstance(poll_data, dict) and poll_data.get("done") is True:
                pid = _extract_cloudaicompanion_project(poll_data.get("response"))
                if pid:
                    log.info(f"[onboardUser] LRO 轮询第 {attempt} 次完成，获取到 project_id: {pid}")
                    return pid
                log.warning("[onboardUser] LRO done=True 但未返回 cloudaicompanionProject")
                return None

        log.warning(f"[onboardUser] 轮询 {_ONBOARD_MAX_POLL_ATTEMPTS} 次后仍未完成")
        return None

    return None


async def fetch_project_id_and_tier(
    access_token: str,
    user_agent: str,
    api_base_url: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
    从 API 获取真实 project_id 和订阅等级（对齐 CLIProxyAPI v8.1.18 两阶段 loadCodeAssist + onboardUser 流程）。

    Args:
        access_token: Google OAuth access token
        user_agent: User-Agent header
        api_base_url: API base URL (e.g., antigravity endpoint)

    Returns:
        (project_id, subscription_tier)
        project_id 获取失败时返回 None（不自行伪造默认 project_id，但保留上游真实返回的 aicode-consumers 等项目 ID）
        subscription_tier 可能是 "free", "pro", "ultra" 或 None
    """
    normalized_base = normalize_antigravity_api_url(api_base_url)
    headers = {
        "User-Agent": user_agent or ANTIGRAVITY_USER_AGENT,
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Accept-Encoding": "gzip",
    }

    project_id: Optional[str] = None
    paid_tier_raw: Optional[str] = None
    current_tier_raw: Optional[str] = None

    try:
        # Pass 1: 完整资格检查 loadCodeAssist
        load_resp = await _do_load_code_assist(normalized_base, headers)
        project_id = _extract_cloudaicompanion_project(load_resp) or None
        paid_tier_raw = _extract_tier_id(load_resp, "paidTier", "paid_tier")
        current_tier_raw = _extract_tier_id(load_resp, "currentTier", "current_tier")
        discovered_endpoint = _validate_dynamic_google_endpoint(
            load_resp.get("endpointUrl") or load_resp.get("endpoint_url")
        )

        # 新账号尚未激活 / 未返回 cloudaicompanionProject 时，走 onboardUser 流程
        if not project_id:
            onboard_tier = _resolve_onboard_tier_id(load_resp)
            log.info(
                f"[fetch_project_id_and_tier] loadCodeAssist 未返回 project_id，触发 onboardUser (tier={onboard_tier})"
            )
            project_id = await _onboard_user(
                normalized_base, headers, onboard_tier, dynamic_endpoint=discovered_endpoint
            )
            if project_id and not paid_tier_raw:
                # 激活完成后再查一次 loadCodeAssist 获取准确的 paidTier / currentTier
                try:
                    second_resp = await _do_load_code_assist(
                        normalized_base, headers, cloudaicompanion_project=project_id
                    )
                    paid_tier_raw = _extract_tier_id(second_resp, "paidTier", "paid_tier") or paid_tier_raw
                    current_tier_raw = _extract_tier_id(second_resp, "currentTier", "current_tier") or current_tier_raw
                except Exception as second_err:
                    log.warning(f"[fetch_project_id_and_tier] onboard 后二次 loadCodeAssist 失败: {second_err}")

        # Pass 2: Pass 1 返回了 project_id 但未返回 paidTier 时，带上 project_id 再查一次（Hub 2.36.0 规范）
        elif not paid_tier_raw:
            try:
                second_resp = await _do_load_code_assist(
                    normalized_base, headers, cloudaicompanion_project=project_id
                )
                second_pid = _extract_cloudaicompanion_project(second_resp)
                if second_pid:
                    project_id = second_pid
                paid_tier_raw = _extract_tier_id(second_resp, "paidTier", "paid_tier") or paid_tier_raw
                current_tier_raw = _extract_tier_id(second_resp, "currentTier", "current_tier") or current_tier_raw
            except Exception as second_err:
                log.warning(f"[fetch_project_id_and_tier] 二次 loadCodeAssist 查询 paidTier 失败: {second_err}")

    except Exception as e:
        log.warning(f"[fetch_project_id_and_tier] loadCodeAssist failed: {type(e).__name__}: {e}")

    raw_tier = paid_tier_raw or current_tier_raw
    subscription_tier = map_subscription_tier(raw_tier)
    if raw_tier:
        log.info(
            f"[fetch_project_id_and_tier] Resolved project_id={project_id}, "
            f"raw_tier='{raw_tier}' -> '{subscription_tier}'"
        )
    elif not project_id:
        log.warning("[fetch_project_id_and_tier] 未能获取到有效的 project_id")

    return project_id, subscription_tier


async def _try_load_code_assist(
    api_base_url: str,
    headers: dict
) -> Tuple[Optional[str], Optional[str]]:
    """兼容旧调用方：单次调用 loadCodeAssist 并返回 (project_id, raw_tier)。"""
    data = await _do_load_code_assist(normalize_antigravity_api_url(api_base_url), headers)
    raw_tier = _extract_tier_id(data, "paidTier", "paid_tier") or _extract_tier_id(
        data, "currentTier", "current_tier"
    )
    project_id = _extract_cloudaicompanion_project(data) or None
    return project_id, raw_tier
