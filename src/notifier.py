# -*- coding: utf-8 -*-
"""
WeCom (企业微信) Webhook notification sender.
Mirrors ZhuLinsen/daily_stock_analysis/src/notification_sender/wechat_sender.py:
- Supports `markdown` (default) and `text` message types
- UTF-8 byte-safe automatic chunking under WeCom's 4096-byte limit
- Reads WECHAT_WEBHOOK_URL from environment / .env if not passed explicitly
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv


WECOM_MAX_BYTES = 3900  # Safe margin under WeCom's 4096-byte UTF-8 limit
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_wechat_webhook(explicit_url: Optional[str] = None) -> Optional[str]:
    if explicit_url and explicit_url.strip():
        return explicit_url.strip()
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)
    url = os.environ.get("WECHAT_WEBHOOK_URL", "").strip()
    return url or None


def save_wechat_webhook(url: str) -> Path:
    """Persist WECHAT_WEBHOOK_URL in local .env file (with 0600 permissions)."""
    clean_url = url.strip()
    lines: List[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    updated = False
    new_lines: List[str] = []
    for line in lines:
        if line.strip().startswith("WECHAT_WEBHOOK_URL="):
            new_lines.append(f"WECHAT_WEBHOOK_URL={clean_url}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"WECHAT_WEBHOOK_URL={clean_url}")
    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    try:
        os.chmod(ENV_PATH, 0o600)
    except OSError:
        pass
    return ENV_PATH


# Emojis from Unicode 7.0–12.0 that frequently render as tofu boxes ([][]) on WeCom clients.
WECOM_UNSAFE_EMOJI_MAP = {
    "🟡": "⚠️",
    "🟠": "⚠️",
    "🧭": "📌",
    "🛡️": "⚠️",
    "🛡": "⚠️",
    "🗣️": "💬",
    "🗣": "💬",
    "🤖": "📌",
}


def _sanitize_wecom_markdown(content: str) -> str:
    """Convert markdown tables/syntax & newer emojis that WeCom renders poorly into clean WeCom-compatible markdown."""
    # WeCom markdown supports headings (#..###), bold (**), links, quote (>), and color tags.
    # Convert markdown tables into clean bullet lines so they look sharp on WeCom mobile/desktop.
    out_lines: List[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        # Skip markdown table separator rows like |---|---|
        if re.match(r"^\|[\s:\-\|]+\|$", stripped):
            continue
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if len(cells) >= 2 and cells[0] not in (
                "指标", "持仓状态", "价格指标", "价格与估值指标", "行动窗口", "关键点位", "时间", "预测事件", "维度", "采集时间"
            ):
                cleaned_row = f"- **{' | '.join(cells[:2])}**" + (f"：{cells[2]}" if len(cells) > 2 and cells[2] else "")
                for bad, safe in WECOM_UNSAFE_EMOJI_MAP.items():
                    cleaned_row = cleaned_row.replace(bad, safe)
                out_lines.append(cleaned_row)
            continue
        # Unescape \$ back to $ for WeCom (WeCom doesn't run KaTeX) and replace tofu-prone emojis
        cleaned = line.replace(r"\$", "$")
        for bad, safe in WECOM_UNSAFE_EMOJI_MAP.items():
            cleaned = cleaned.replace(bad, safe)
        out_lines.append(cleaned)
    return "\n".join(out_lines)


def split_utf8_chunks(text: str, max_bytes: int = WECOM_MAX_BYTES) -> List[str]:
    """Split text along line boundaries so each chunk is <= max_bytes in UTF-8."""
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]

    chunks: List[str] = []
    current_lines: List[str] = []
    current_bytes = 0

    for line in text.splitlines(keepends=True):
        line_bytes = len(line.encode("utf-8"))
        if line_bytes > max_bytes:
            if current_lines:
                chunks.append("".join(current_lines).strip())
                current_lines, current_bytes = [], 0
            # Hard-split an extraordinarily long single line
            encoded = line.encode("utf-8")
            start = 0
            while start < len(encoded):
                part = encoded[start : start + max_bytes].decode("utf-8", errors="ignore")
                chunks.append(part.strip())
                start += len(part.encode("utf-8"))
            continue

        if current_bytes + line_bytes > max_bytes and current_lines:
            chunks.append("".join(current_lines).strip())
            current_lines = [line]
            current_bytes = line_bytes
        else:
            current_lines.append(line)
            current_bytes += line_bytes

    if current_lines:
        chunks.append("".join(current_lines).strip())
    return [c for c in chunks if c]


def send_wechat_markdown(
    content: str,
    webhook_url: Optional[str] = None,
    *,
    msg_type: str = "markdown",
    sanitize: bool = True,
    timeout: int = 10,
) -> Dict[str, Any]:
    """Send markdown/text content to WeCom webhook, chunking automatically if > 4096 bytes."""
    url = load_wechat_webhook(webhook_url)
    if not url:
        raise ValueError("未配置 WECHAT_WEBHOOK_URL，请提供企业微信 Webhook URL。")
    if not url.startswith(("http://", "https://")):
        raise ValueError("企业微信 Webhook URL 必须以 http:// 或 https:// 开头。")

    body = _sanitize_wecom_markdown(content) if (sanitize and msg_type == "markdown") else content.replace(r"\$", "$")
    chunks = split_utf8_chunks(body, max_bytes=WECOM_MAX_BYTES)
    total = len(chunks)
    responses: List[Dict[str, Any]] = []

    for idx, chunk in enumerate(chunks, start=1):
        prefix = f"（{idx}/{total}）\n" if total > 1 else ""
        payload = (
            {"msgtype": "markdown", "markdown": {"content": prefix + chunk}}
            if msg_type == "markdown"
            else {"msgtype": "text", "text": {"content": prefix + chunk}}
        )
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        responses.append(data)
        if data.get("errcode") != 0:
            raise RuntimeError(f"企业微信推送失败 (第{idx}/{total}段): errcode={data.get('errcode')}, errmsg={data.get('errmsg')}")
        if idx < total:
            time.sleep(0.5)

    return {"ok": True, "chunks_sent": total, "responses": responses}
