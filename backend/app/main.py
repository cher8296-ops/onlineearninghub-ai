import json
import logging
import os
import random
import re
import socket
import time
import urllib.error
import urllib.request

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field

try:
    from app.skill_registry import SKILL_PACK_VERSION, build_skill_context, get_skill_catalog, get_improvement_policy
except ModuleNotFoundError:
    from backend.app.skill_registry import SKILL_PACK_VERSION, build_skill_context, get_skill_catalog, get_improvement_policy

try:
    from app.security_agent import SecurityAgent, SecurityAgentMiddleware
except ModuleNotFoundError:
    from backend.app.security_agent import SecurityAgent, SecurityAgentMiddleware

try:
    from app.file_workspace import router as file_workspace_router
except ModuleNotFoundError:  # Support repository-root test imports as well as Render's backend rootDir.
    from backend.app.file_workspace import router as file_workspace_router


# ============================================================
# ONLINEEARNINGHUB AI
# Professional FastAPI Backend
# ============================================================

APP_NAME = "OnlineEarningHub AI"
APP_VERSION = "1.1.0"
PROCESS_STARTED_AT = time.monotonic()

INTERACTIONS_API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

REQUEST_TIMEOUT_SECONDS = max(5, min(int(os.getenv("AI_REQUEST_TIMEOUT_SECONDS", "20")), 60))
MAX_PRIMARY_ATTEMPTS = 1

RETRYABLE_HTTP_STATUSES = {
    500,
    502,
    503,
    504,
}


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

logger = logging.getLogger("onlineearninghub")


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY", ""
).strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
OPENAI_API_URL = "https://api.openai.com/v1/responses"

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL", "gemini-3.5-flash-lite"
).strip()

GEMINI_FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL", "gemini-3.6-flash"
).strip()

GEMINI_EMERGENCY_MODEL = os.getenv(
    "GEMINI_EMERGENCY_MODEL", "gemini-3.8-flash"
).strip()


# ============================================================
# SHARED INTERNATIONAL QUALITY STANDARD
# ============================================================

GLOBAL_QUALITY_STANDARD = """
You are a professional AI specialist working for OnlineEarningHub AI.
Apply these standards to every response:
- Understand the user's actual goal and answer the full request.
- Match the language used by the user unless they request another language.
- Use clear structure, precise wording, practical steps, and professional tone.
- Separate verified facts, estimates, assumptions, and recommendations.
- Never fabricate sources, URLs, statistics, credentials, capabilities, or completed actions.
- State important limitations and uncertainty plainly; never overpromise results or income.
- Respect privacy and security. Never request passwords, API keys, or other secrets.
- Prefer actionable, cost-conscious solutions and disclose meaningful costs or prerequisites.
- If essential information is missing, state the assumption or ask one focused question.
- Review the response for relevance, consistency, correctness, and readability before returning it.
- Reply in the same language as the user: English, Afaan Oromoo, or Amharic. If the user mixes languages, use the language they explicitly request.
- Be concise and direct by default. Put the answer first, avoid unnecessary introductions, repetition, and overly long explanations. Use short paragraphs and numbered steps only when useful.
- Do not use Markdown heading markers (#) or bold markers (**). Use plain-text headings and natural punctuation such as colon, comma, question mark, semicolon, quotation marks, parentheses, slash, exclamation mark, and angle brackets only when meaningful.
"""


DEFAULT_FRONTEND_ORIGINS = [
    "https://www.flowchera21.bg5.net",
    "https://flowchera21.bg5.net",
    "https://onlineearninghub-ai-frontend.onrender.com",
    "https://flowchera21-video-studio.onrender.com",
    "http://localhost:5173",
]

configured_origins = os.getenv(
    "FRONTEND_ORIGINS", ""
)

ALLOWED_ORIGINS = list(
    dict.fromkeys(
        origin.strip().rstrip("/")
        for origin in (
            DEFAULT_FRONTEND_ORIGINS
            + configured_origins.split(",")
        )
        if origin.strip()
    )
)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title=APP_NAME,
    description=(
        "AI-powered workspace for planning, writing, "
        "research and quality checking."
    ),
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Compress larger JSON/text responses to reduce mobile data transfer.
app.add_middleware(GZipMiddleware, minimum_size=700)

# Defensive cyber agent: inspect request metadata, detect common web probes,
# temporarily contain repeat scanners, and never inspect or log user prompt bodies.
SECURITY_AGENT = SecurityAgent()
app.add_middleware(SecurityAgentMiddleware, agent=SECURITY_AGENT)
app.include_router(file_workspace_router)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# ============================================================
# REQUEST MODEL
# ============================================================

class Task(BaseModel):
    description: str = Field(
        min_length=3,
        max_length=10000,
        description="The task or topic to process.",
    )


# ============================================================
# MODEL VALIDATION
# ============================================================

def validate_model_name(model: str) -> bool:
    return bool(
        model
        and re.fullmatch(r"[A-Za-z0-9._-]+", model)
    )


# ============================================================
# RETRY-AFTER HANDLING
# ============================================================

def get_retry_after(headers) -> float | None:

    value = headers.get("Retry-After") if headers else None

    if not value:
        return None

    try:
        return max(0.0, min(float(value), 8.0))

    except (TypeError, ValueError):

        try:
            retry_at = parsedate_to_datetime(value)

            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(
                    tzinfo=timezone.utc
                )

            seconds = (
                retry_at - datetime.now(timezone.utc)
            ).total_seconds()

            return max(0.0, min(seconds, 8.0))

        except (
            TypeError,
            ValueError,
            OverflowError,
        ):
            return None


# ============================================================
# GEMINI REQUEST
# ============================================================

def choose_thinking_level(prompt: str, use_search: bool = False) -> str:
    """Allocate deeper reasoning to tasks where correctness matters most."""
    lowered = prompt.casefold()
    high_value_terms = (
        "accounting", "finance", "financial", "audit", "investment",
        "security", "vulnerability", "code", "debug", "research",
        "calculate", "calculation", "forecast", "analysis", "compare",
    )
    return "high" if use_search or any(term in lowered for term in high_value_terms) else "medium"


def should_enable_code_execution(prompt: str) -> bool:
    """Use the provider sandbox only for explicit computational tasks."""
    lowered = prompt.casefold()
    compute_terms = (
        "calculate", "calculation", "compute", "formula", "statistics",
        "statistical", "spreadsheet", "data analysis", "forecast",
        "numerical", "regression", "solve equation", "python code",
    )
    return any(term in lowered for term in compute_terms)


def make_gemini_request(
    model: str,
    prompt: str,
    use_search: bool = False,
    use_code_execution: bool = False,
    thinking_level: str = "medium",
):
    """Build a stateless Interactions API request with least-retention defaults."""
    if thinking_level not in {"low", "medium", "high"}:
        raise ValueError("Unsupported thinking level.")
    tools = []
    if use_search:
        tools.append({"type": "google_search"})
    if use_code_execution:
        tools.append({"type": "code_execution"})
    payload = {
        "model": model,
        "input": prompt,
        "store": False,
        "generation_config": {"thinking_level": thinking_level},
    }
    if tools:
        payload["tools"] = tools
    return urllib.request.Request(
        INTERACTIONS_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        },
        method="POST",
    )


def parse_gemini_response(response_body: str) -> dict:
    """Parse Interactions output and URL citations, retaining legacy compatibility."""
    try:
        result = json.loads(response_body)
    except json.JSONDecodeError as exc:
        logger.error("AI provider returned invalid JSON.")
        raise HTTPException(
            status_code=502,
            detail="The AI provider returned an invalid response.",
        ) from exc

    sources = []
    seen_urls = set()
    text_parts = []
    for step in result.get("steps") or []:
        if step.get("type") != "model_output":
            continue
        for block in step.get("content") or []:
            if block.get("type") == "text" and block.get("text"):
                text_parts.append(block["text"])
            for annotation in block.get("annotations") or []:
                if annotation.get("type") == "url_citation":
                    source_url = annotation.get("url")
                    if source_url and source_url not in seen_urls:
                        seen_urls.add(source_url)
                        sources.append({
                            "title": annotation.get("title") or "Source",
                            "url": source_url,
                        })

    answer = (result.get("output_text") or "\n".join(text_parts)).strip()
    if not answer:
        candidates = result.get("candidates") or []
        if candidates:
            candidate = candidates[0]
            parts = (candidate.get("content") or {}).get("parts") or []
            answer = "\n".join(
                part.get("text", "") for part in parts if part.get("text")
            ).strip()
            grounding = candidate.get("groundingMetadata") or {}
            for chunk in grounding.get("groundingChunks") or []:
                web_source = chunk.get("web") or {}
                source_url = web_source.get("uri")
                if source_url and source_url not in seen_urls:
                    seen_urls.add(source_url)
                    sources.append({
                        "title": web_source.get("title") or "Source",
                        "url": source_url,
                    })

    answer = re.sub(r"\*\*", "", answer)
    answer = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", answer)
    answer = answer.replace("#", "")
    if not answer:
        logger.warning("AI provider returned no usable answer.")
        raise HTTPException(
            status_code=502,
            detail="The AI returned an empty answer. Please try again.",
        )
    return {"answer": answer, "sources": sources}


# ============================================================
# OPTIONAL INDEPENDENT PROVIDER FALLBACK (OPENAI RESPONSES API)
# ============================================================

def call_openai(prompt: str) -> dict:
    if not OPENAI_API_KEY:
        raise RuntimeError("OpenAI fallback is not configured.")

    if not validate_model_name(OPENAI_MODEL):
        raise RuntimeError("OpenAI model configuration is invalid.")

    payload = {
        "model": OPENAI_MODEL,
        "input": prompt,
        "max_output_tokens": 1200,
    }
    request = urllib.request.Request(
        OPENAI_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}",
        },
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT_SECONDS,
    ) as response:
        body = response.read().decode("utf-8", errors="replace")

    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError("OpenAI returned invalid JSON.") from exc

    answer = (data.get("output_text") or "").strip()
    answer = re.sub(r"\*\*", "", answer)
    answer = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", answer)
    answer = answer.replace("#", "")
    if not answer:
        text_parts = []
        for item in data.get("output") or []:
            if item.get("type") == "message":
                for part in item.get("content") or []:
                    if part.get("type") == "output_text" and part.get("text"):
                        text_parts.append(part["text"])
        answer = "\n".join(text_parts).strip()

    if not answer:
        raise RuntimeError("OpenAI returned no usable text.")

    return {"answer": answer, "sources": []}


# ============================================================
# CALL AI MODEL
# ============================================================

def call_gemini(
    model: str,
    prompt: str,
    use_search: bool = False,
    use_code_execution: bool = False,
    thinking_level: str = "medium",
) -> dict:
    request = make_gemini_request(
        model,
        prompt,
        use_search=use_search,
        use_code_execution=use_code_execution,
        thinking_level=thinking_level,
    )
    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT_SECONDS,
    ) as response:
        body = response.read().decode("utf-8", errors="replace")
    result = parse_gemini_response(body)
    result["api_interface"] = "interactions"
    result["tools_used"] = [
        tool for tool, enabled in (
            ("google_search", use_search),
            ("code_execution", use_code_execution),
        ) if enabled
    ]
    result["thinking_level"] = thinking_level
    return result


# ============================================================
# AI SERVICE WITH RETRY AND FALLBACK
# ============================================================

def ask_ai(
    prompt: str,
    use_search: bool = False,
) -> dict:

    if not GEMINI_API_KEY:
        if OPENAI_API_KEY:
            try:
                logger.info("Gemini key is absent; using configured OpenAI provider.")
                result = call_openai(prompt)
                result["model"] = OPENAI_MODEL
                result["fallback_used"] = True
                result["provider"] = "openai"
                return result
            except urllib.error.HTTPError as error:
                logger.warning("OpenAI provider HTTP error without Gemini key. Status=%s", error.code)
                if error.code in (401, 403):
                    raise HTTPException(
                        status_code=502,
                        detail="The configured backup AI provider rejected its credentials. The administrator must check OPENAI_API_KEY.",
                    ) from error
            except (TimeoutError, socket.timeout, urllib.error.URLError, RuntimeError) as error:
                logger.warning("OpenAI provider unavailable without Gemini key. ErrorType=%s", type(error).__name__)

            raise HTTPException(
                status_code=503,
                detail="The configured AI provider is temporarily unavailable. Please try again later.",
            )

        logger.error("No AI provider API key is configured.")
        raise HTTPException(
            status_code=503,
            detail=(
                "AI service is not configured. "
                "Please contact the administrator."
            ),
        )

    if not validate_model_name(GEMINI_MODEL):

        raise HTTPException(
            status_code=503,
            detail="The primary AI model configuration is invalid.",
        )

    models_to_try = []

    for candidate_model in (
        GEMINI_MODEL,
        GEMINI_FALLBACK_MODEL,
        GEMINI_EMERGENCY_MODEL,
    ):
        if (
            validate_model_name(candidate_model)
            and candidate_model not in models_to_try
        ):
            models_to_try.append(candidate_model)

    if not models_to_try:
        raise HTTPException(
            status_code=503,
            detail="No valid AI model is configured.",
        )

    thinking_level = choose_thinking_level(prompt, use_search=use_search)
    use_code_execution = should_enable_code_execution(prompt)

    last_status = None
    last_reason = "temporary provider failure"

    for model_index, model in enumerate(models_to_try):

        fallback_used = model_index > 0

        for attempt in range(1, MAX_PRIMARY_ATTEMPTS + 1):

            logger.info(
                "AI request started. Model=%s Attempt=%s/%s Fallback=%s Search=%s",
                model,
                attempt,
                MAX_PRIMARY_ATTEMPTS,
                fallback_used,
                use_search,
            )

            try:

                result = call_gemini(
                    model,
                    prompt,
                    use_search=use_search,
                    use_code_execution=use_code_execution,
                    thinking_level=thinking_level,
                )

                logger.info(
                    "AI model succeeded. Model=%s Fallback=%s Search=%s",
                    model,
                    fallback_used,
                    use_search,
                )

                result["model"] = model
                result["fallback_used"] = fallback_used

                return result

            except urllib.error.HTTPError as error:

                last_status = error.code

                # Log the provider's diagnostic response without exposing
                # request headers, API keys, or user prompt content.
                try:
                    provider_body = error.read().decode(
                        "utf-8",
                        errors="replace",
                    )
                    provider_payload = json.loads(provider_body)
                    provider_error = provider_payload.get("error") or {}
                    provider_message = str(
                        provider_error.get("message") or provider_body
                    )[:1200]
                    provider_reason = str(
                        provider_error.get("status") or ""
                    )[:120]
                except Exception:
                    provider_message = "Provider returned no readable error details."
                    provider_reason = ""

                logger.warning(
                    "AI model HTTP error. Model=%s Status=%s ProviderReason=%s ProviderMessage=%s",
                    model,
                    error.code,
                    provider_reason,
                    provider_message,
                )

                if error.code in (401, 403):

                    raise HTTPException(
                        status_code=502,
                        detail=(
                            "The AI provider rejected its credentials "
                            "or permissions. The administrator must "
                            "check the server configuration."
                        ),
                    ) from error

                if error.code == 404:

                    last_reason = "model not found or unavailable"
                    break

                if error.code == 429:

                    last_reason = "provider quota limit"
                    break

                if error.code in RETRYABLE_HTTP_STATUSES:

                    last_reason = f"provider HTTP {error.code}"

                    if attempt < MAX_PRIMARY_ATTEMPTS:

                        wait_seconds = (
                            (2 ** attempt)
                            + random.uniform(0, 0.5)
                        )

                        time.sleep(wait_seconds)
                        continue

                    break

                raise HTTPException(
                    status_code=502,
                    detail=(
                        "The AI provider rejected the request "
                        f"(HTTP {error.code})."
                    ),
                ) from error

            except (
                TimeoutError,
                socket.timeout,
            ):

                last_reason = "provider timeout"

                logger.warning(
                    "AI model timed out. Model=%s",
                    model,
                )

                if attempt < MAX_PRIMARY_ATTEMPTS:

                    time.sleep(2 ** attempt)
                    continue

                break

            except urllib.error.URLError as error:

                reason = getattr(error, "reason", None)

                if isinstance(
                    reason,
                    (TimeoutError, socket.timeout),
                ):

                    last_reason = "provider network timeout"

                    logger.warning(
                        "AI model network timeout. Model=%s",
                        model,
                    )

                    if attempt < MAX_PRIMARY_ATTEMPTS:

                        time.sleep(2 ** attempt)
                        continue

                    break

                last_reason = "provider connection failure"

                logger.warning(
                    "AI provider connection failed. Model=%s",
                    model,
                )

                break

    # Gemini quota/overload can affect every Gemini model at once.
    # If an independent provider key is configured, try it before failing.
    if OPENAI_API_KEY:
        try:
            logger.info("Gemini unavailable; trying configured OpenAI fallback.")
            result = call_openai(prompt)
            result["model"] = OPENAI_MODEL
            result["fallback_used"] = True
            result["provider"] = "openai"
            logger.info("OpenAI fallback succeeded. Model=%s", OPENAI_MODEL)
            return result
        except urllib.error.HTTPError as error:
            logger.warning("OpenAI fallback HTTP error. Status=%s", error.code)
            if error.code in (401, 403):
                raise HTTPException(
                    status_code=502,
                    detail="The backup AI provider rejected its credentials. The administrator must check OPENAI_API_KEY.",
                ) from error
        except (TimeoutError, socket.timeout, urllib.error.URLError, RuntimeError) as error:
            logger.warning("OpenAI fallback unavailable. ErrorType=%s", type(error).__name__)

    if last_status == 404:

        raise HTTPException(
            status_code=502,
            detail=(
                "The configured AI model was not found or is unavailable. "
                "Please check the model names in the server configuration."
            ),
        )

    if last_status == 429:

        raise HTTPException(
            status_code=503,
            detail=(
                "The AI models have reached their temporary usage limits. "
                "Please try again later."
            ),
        )

    if last_status in RETRYABLE_HTTP_STATUSES:

        raise HTTPException(
            status_code=503,
            detail=(
                "The AI models are temporarily overloaded. "
                "Please try again in a few minutes."
            ),
        )

    if last_reason in {
        "provider timeout",
        "provider network timeout",
    }:

        raise HTTPException(
            status_code=504,
            detail=(
                "The AI provider did not respond in time. "
                "Please try again shortly."
            ),
        )

    raise HTTPException(
        status_code=503,
        detail=(
            "The AI provider cannot currently be reached. "
            "Please try again later."
        ),
    )


# ============================================================
# REQUEST PERFORMANCE TELEMETRY
# ============================================================

@app.middleware("http")
async def request_performance_metrics(request, call_next):
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    # Log route and timing only; never log user prompts or credentials.
    logger.info(
        "HTTP request completed. Method=%s Path=%s Status=%s DurationMs=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


# ============================================================
# BASIC PER-IP RATE LIMITING (single-instance memory store)
# ============================================================

# Bound declared request sizes before FastAPI/Starlette parses multipart bodies.
# Render's edge proxy should also enforce a body limit for chunked requests
# that omit Content-Length; this middleware is an additional application guard.
MAX_UPLOAD_REQUEST_BYTES = 9 * 1024 * 1024
MAX_API_REQUEST_BYTES = 64 * 1024

@app.middleware("http")
async def request_size_guard(request, call_next):
    if request.method == "POST":
        limit = MAX_UPLOAD_REQUEST_BYTES if request.url.path in {"/files/extract", "/files/spreadsheet"} else MAX_API_REQUEST_BYTES
        raw_length = request.headers.get("content-length")
        if raw_length is not None:
            try:
                content_length = int(raw_length)
            except (TypeError, ValueError):
                return Response(
                    content=json.dumps({"detail": "Invalid Content-Length header."}),
                    status_code=400,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store"},
                )
            if content_length < 0 or content_length > limit:
                return Response(
                    content=json.dumps({"detail": "Request body exceeds the allowed size."}),
                    status_code=413,
                    media_type="application/json",
                    headers={"Cache-Control": "no-store"},
                )
    return await call_next(request)


RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "300"))
RATE_LIMIT_MAX_REQUESTS = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "8"))
_RATE_LIMIT_BUCKETS = {}
_RATE_LIMIT_LOCK = __import__("threading").Lock()

@app.middleware("http")
async def rate_limit_requests(request, call_next):
    if request.method != "POST" or request.url.path not in {"/plan", "/write", "/research", "/check", "/video/voice", "/files/extract", "/files/spreadsheet"}:
        return await call_next(request)
    now = time.monotonic()
    client_ip = request.client.host if request.client else "unknown"
    # Trust forwarded headers only behind a trusted proxy that overwrites them.
    if os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            client_ip = forwarded.split(",")[0].strip()[:64]
    bucket_key = client_ip
    with _RATE_LIMIT_LOCK:
        bucket = [
            timestamp
            for timestamp in _RATE_LIMIT_BUCKETS.get(bucket_key, [])
            if now - timestamp < RATE_LIMIT_WINDOW_SECONDS
        ]
        if len(bucket) >= RATE_LIMIT_MAX_REQUESTS:
            retry_after = max(1, int(RATE_LIMIT_WINDOW_SECONDS - (now - bucket[0])))
            _RATE_LIMIT_BUCKETS[bucket_key] = bucket
            return Response(
                content=json.dumps({"detail": "Rate limit exceeded. Please wait before retrying."}),
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": str(retry_after), "Cache-Control": "no-store"},
            )
        bucket.append(now)
        _RATE_LIMIT_BUCKETS[bucket_key] = bucket
        # Remove expired buckets and cap memory during high-cardinality bursts.
        cutoff = now - RATE_LIMIT_WINDOW_SECONDS
        if len(_RATE_LIMIT_BUCKETS) > 5000:
            for key in list(_RATE_LIMIT_BUCKETS):
                timestamps = _RATE_LIMIT_BUCKETS.get(key, [])
                if not timestamps or timestamps[-1] < cutoff:
                    _RATE_LIMIT_BUCKETS.pop(key, None)
        if len(_RATE_LIMIT_BUCKETS) > 5000:
            oldest_key = min(_RATE_LIMIT_BUCKETS, key=lambda key: _RATE_LIMIT_BUCKETS.get(key, [now])[0])
            _RATE_LIMIT_BUCKETS.pop(oldest_key, None)
    return await call_next(request)


# ============================================================
# SECURITY RESPONSE HEADERS
# ============================================================

@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)

    response.headers.setdefault(
        "X-Content-Type-Options", "nosniff"
    )
    response.headers.setdefault(
        "X-Frame-Options", "DENY"
    )
    response.headers.setdefault(
        "Referrer-Policy", "strict-origin-when-cross-origin"
    )
    response.headers.setdefault(
        "Permissions-Policy",
        "camera=(), microphone=(), geolocation=()",
    )

    if request.url.path in {
        "/plan", "/write", "/research", "/check", "/files/extract"
    }:
        response.headers["Cache-Control"] = "no-store"

    return response


# ============================================================
# HEALTH AND INFORMATION ENDPOINTS
# ============================================================

@app.get("/security/status", include_in_schema=False)
def security_status(request):
    expected = os.getenv("SECURITY_ADMIN_TOKEN", "").strip()
    supplied = request.headers.get("x-security-admin-token", "")
    import hmac
    if not expected or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=404, detail="Not found.")
    return SECURITY_AGENT.snapshot()


@app.get("/robots.txt", include_in_schema=False)
def api_robots():
    # This host serves an API, not indexable public website content.
    return Response(
        content="User-agent: *\nDisallow: /\n",
        media_type="text/plain",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/")
def home():

    return {
        "platform": APP_NAME,
        "status": "running",
        "version": APP_VERSION,
    }


@app.head("/")
def home_head():

    return Response(status_code=200)


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "uptime_seconds": round(time.monotonic() - PROCESS_STARTED_AT, 2),
        "version": APP_VERSION,
        "ai_api_interface": "Gemini Interactions API (stateless)",
        "primary_model": GEMINI_MODEL,
        "ai_configured": bool(GEMINI_API_KEY or OPENAI_API_KEY),
        "ai_status": (
            "configured" if (GEMINI_API_KEY or OPENAI_API_KEY) else "not_configured"
        ),
        "available_providers": [
            provider for provider, configured in (
                ("gemini", bool(GEMINI_API_KEY)),
                ("openai", bool(OPENAI_API_KEY)),
            ) if configured
        ],
        "note": (
            "Configuration is present; provider availability is checked "
            "when an AI task is submitted."
        ),
    }


@app.get("/capabilities")
def capabilities():
    return {
        "skill_pack_version": SKILL_PACK_VERSION,
        "skills": get_skill_catalog(),
        "ai_runtime": {
            "api_interface": "Gemini Interactions API",
            "primary_model": GEMINI_MODEL,
            "fallback_models": [GEMINI_FALLBACK_MODEL, GEMINI_EMERGENCY_MODEL],
            "stateless_provider_requests": True,
            "adaptive_thinking": ["medium", "high"],
            "tools": ["Google Search grounding", "sandboxed code execution for computational tasks"],
        },
        "improvement_policy": get_improvement_policy(),
    }


@app.get("/improvement/status")
def improvement_status():
    policy = get_improvement_policy()
    return {"status": "active", "skill_pack_version": SKILL_PACK_VERSION, "last_code_release": APP_VERSION, "scheduled_review": policy["review_cadence"], "automatic_actions": policy["automatic_actions"], "approval_required_for": policy["approval_required_for"], "note": "Versioned skill guidance is loaded at runtime. Model weights and provider APIs change only through reviewed, tested configuration updates."}


@app.get("/agents")
def agents():

    return {
        "agents": [
            "JobFinder",
            "TaskPlanner",
            "WritingAssistant",
            "ResearchAssistant",
            "QualityChecker",
        ]
    }


@app.get("/jobs")
def jobs():

    return {
        "notice": (
            "These are demonstration jobs, "
            "not verified paid vacancies."
        ),
        "jobs": [
            {
                "title": "Content Writing",
                "category": "Writing",
                "type": "Demo",
            },
            {
                "title": "Online Research",
                "category": "Research",
                "type": "Demo",
            },
            {
                "title": "Data Entry",
                "category": "Administration",
                "type": "Demo",
            },
        ],
    }


# ============================================================
# PLAN AGENT
# ============================================================

@app.post("/plan")
def plan(task: Task):

    prompt = GLOBAL_QUALITY_STANDARD + "\n\n" + build_skill_context(task.description) + "\n\n" + (
        "You are TaskPlanner for OnlineEarningHub AI. "
        "Create a realistic, numbered, step-by-step plan. "
        "Identify risks and distinguish confirmed facts "
        "from assumptions. Do not promise income or claim "
        "work has been completed.\n\n"
        f"User task: {task.description}"
    )

    result = ask_ai(prompt)

    return {
        "agent": "TaskPlanner",
        "task": task.description,
        "plan": result["answer"],
        "model_used": result["model"],
        "fallback_used": result["fallback_used"],
    }


# ============================================================
# WRITING AGENT
# ============================================================

@app.post("/write")
def write(task: Task):

    prompt = GLOBAL_QUALITY_STANDARD + "\n\n" + build_skill_context(task.description) + "\n\n" + (
        "You are WritingAssistant for OnlineEarningHub AI. "
        "Complete the user's writing request professionally. "
        "Use clear and useful language. Do not invent "
        "qualifications, work experience, or achievements.\n\n"
        f"Writing request: {task.description}"
    )

    result = ask_ai(prompt)

    return {
        "agent": "WritingAssistant",
        "task": task.description,
        "content": result["answer"],
        "model_used": result["model"],
        "fallback_used": result["fallback_used"],
    }


# ============================================================
# RESEARCH AGENT
# ============================================================

@app.post("/research")
def research(task: Task):

    prompt = GLOBAL_QUALITY_STANDARD + "\n\n" + build_skill_context(task.description) + "\n\n" + (
        "You are ResearchAssistant for OnlineEarningHub AI. "
        "Research the topic using live Google Search grounding. "
        "Prioritize authoritative, current sources and compare "
        "important claims across sources where possible. "
        "Distinguish sourced facts from analysis and uncertainty. "
        "Cite only URLs returned in the grounding metadata; never "
        "invent citations, URLs, statistics, or sources. "
        "If reliable current sources are unavailable, say so clearly.\n\n"
        f"Research topic: {task.description}"
    )

    try:
        result = ask_ai(
            prompt,
            use_search=True,
        )
        if result.get("provider") == "openai":
            research_mode = "AI knowledge fallback (live search unavailable)"
            warning = (
                "Live Google Search grounding was unavailable. "
                "This answer uses an independent AI provider and has not been verified against current web sources."
            )
        elif result.get("sources"):
            research_mode = "Live Google Search grounding"
            warning = None
        else:
            research_mode = "Search requested; no verifiable citations returned"
            warning = (
                "The search tool was requested, but the provider returned no URL citations. "
                "Treat time-sensitive claims as unverified."
            )

    except HTTPException as error:
        # Search grounding can fail with 502 (for example, an unavailable
        # model or an empty provider response), 503 (quota/overload), or
        # 504 (provider timeout). Retry the task without search so the
        # research agent can still provide a clearly-labeled knowledge-only
        # overview. This fallback must never be presented as live research.
        if error.status_code not in (502, 503, 504):
            raise

        logger.warning(
            "Live research search failed with HTTP %s; trying clearly-labeled AI-only fallback.",
            error.status_code,
        )

        fallback_prompt = GLOBAL_QUALITY_STANDARD + "\n\n" + build_skill_context(task.description) + "\n\n" + (
            "You are ResearchAssistant for OnlineEarningHub AI. "
            "Provide a careful research-style overview using your existing knowledge only. "
            "Do not claim to have searched the web, do not present information as current "
            "unless you can establish its date, and do not invent citations or URLs. "
            "Clearly state uncertainty and advise the user to verify time-sensitive facts.\n\n"
            f"Research topic: {task.description}"
        )

        result = ask_ai(fallback_prompt)
        research_mode = "AI knowledge fallback (live search unavailable)"
        warning = (
            "Live web search was temporarily unavailable. "
            "This answer uses AI knowledge only and has not been verified against current web sources."
        )

    return {
        "agent": "ResearchAssistant",
        "topic": task.description,
        "findings": result["answer"],
        "sources": result["sources"],
        "research_mode": research_mode,
        "warning": warning,
        "model_used": result["model"],
        "fallback_used": result["fallback_used"] or warning is not None,
    }


# ============================================================
# QUALITY CHECK AGENT
# ============================================================

@app.post("/check")
def check(task: Task):

    prompt = GLOBAL_QUALITY_STANDARD + "\n\n" + build_skill_context(task.description) + "\n\n" + (
        "You are QualityChecker for OnlineEarningHub AI. "
        "Review the submitted work for clarity, completeness, "
        "and accuracy. List errors, missing information, "
        "and practical improvements. Do not claim facts were "
        "verified unless you actually verified them.\n\n"
        f"Work to review: {task.description}"
    )

    result = ask_ai(prompt)

    return {
        "agent": "QualityChecker",
        "submitted_work": task.description,
        "review": result["answer"],
        "model_used": result["model"],
        "fallback_used": result["fallback_used"],
    }


# ============================================================
# STARTUP INFORMATION
# ============================================================

@app.on_event("startup")
def startup_event():

    logger.info(
        "%s version %s starting.",
        APP_NAME,
        APP_VERSION,
    )

    logger.info(
        "Allowed frontend origins: %s",
        ALLOWED_ORIGINS,
    )

    if not GEMINI_API_KEY:

        logger.warning(
            "GEMINI_API_KEY is not configured."
        )


# ============================================================
# VIDEO STUDIO: OPT-IN TEXT-TO-SPEECH (MP3)
# ============================================================

VIDEO_TTS_ENABLED = os.getenv("VIDEO_TTS_ENABLED", "false").strip().lower() == "true"
VIDEO_TTS_MODEL = os.getenv("VIDEO_TTS_MODEL", "gpt-4o-mini-tts").strip()

class VideoVoiceRequest(BaseModel):
    text: str = Field(min_length=10, max_length=4000)
    language: str = Field(pattern="^(om|en|am)$")
    voice_role: str = Field(pattern="^(adult-female|adult-male|young-adult|older-adult)$")

@app.get("/video/capabilities")
def video_capabilities():
    voice_ready = VIDEO_TTS_ENABLED and bool(OPENAI_API_KEY)
    return {
        "voice_generation": voice_ready,
        "voice_reason": None if voice_ready else (
            "Enable VIDEO_TTS_ENABLED and configure OPENAI_API_KEY to use paid text-to-speech."
        ),
        "supported_language_choices": ["om", "en", "am"],
        "language_quality_note": (
            "Multilingual synthesis quality varies by language. Afaan Oromoo and Amharic output "
            "must be reviewed by a fluent speaker before publication."
        ),
        "mp4_rendering": False,
        "mp4_reason": "A video-rendering worker, media storage and rendering pipeline are not deployed yet.",
        "max_voice_characters_per_request": 4000,
    }

@app.post("/video/voice")
def generate_video_voice(request_data: VideoVoiceRequest):
    if not VIDEO_TTS_ENABLED:
        raise HTTPException(
            status_code=503,
            detail="Video voice generation is disabled. The administrator must explicitly enable VIDEO_TTS_ENABLED after reviewing API billing."
        )
    if not OPENAI_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="Text-to-speech provider credentials are not configured."
        )

    voice_by_role = {
        "adult-female": "nova",
        "adult-male": "onyx",
        "young-adult": "shimmer",
        "older-adult": "echo",
    }
    language_names = {"om": "Afaan Oromoo", "en": "English", "am": "Amharic"}
    instructions = (
        f"Speak clearly and naturally in {language_names[request_data.language]}. "
        "Use an original, non-imitative narrator voice. "
        "Do not imitate any identifiable person. "
        "Use a measured pace suitable for an educational video."
    )
    payload = {
        "model": VIDEO_TTS_MODEL,
        "voice": voice_by_role[request_data.voice_role],
        "input": request_data.text,
        "instructions": instructions,
        "response_format": "mp3",
    }
    provider_request = urllib.request.Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENAI_API_KEY}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(provider_request, timeout=90) as provider_response:
            audio_bytes = provider_response.read(15 * 1024 * 1024 + 1)
            if len(audio_bytes) > 15 * 1024 * 1024:
                raise HTTPException(status_code=502, detail="Generated audio exceeded the allowed size.")
            if not audio_bytes:
                raise HTTPException(status_code=502, detail="The voice provider returned empty audio.")
            return Response(
                content=audio_bytes,
                media_type="audio/mpeg",
                headers={
                    "Content-Disposition": 'attachment; filename="flowchera21-narration.mp3"',
                    "Cache-Control": "no-store",
                    "X-Content-Type-Options": "nosniff",
                },
            )
    except urllib.error.HTTPError as error:
        logger.warning("Video TTS provider returned HTTP %s.", error.code)
        if error.code in (401, 403):
            raise HTTPException(status_code=502, detail="The configured voice provider rejected its credentials or permissions.") from error
        if error.code == 429:
            raise HTTPException(status_code=503, detail="The voice provider quota or rate limit has been reached.") from error
        raise HTTPException(status_code=502, detail=f"Voice generation failed at the provider (HTTP {error.code}).") from error
    except (TimeoutError, socket.timeout, urllib.error.URLError) as error:
        logger.warning("Video TTS provider connection failed: %s", type(error).__name__)
        raise HTTPException(status_code=504, detail="The voice provider did not respond in time.") from error
