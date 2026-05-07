"""File download helpers used by arXiv download tools."""

from __future__ import annotations

import time
from html.parser import HTMLParser
from html import unescape
from pathlib import Path
import re
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from ..config import Settings

settings = Settings()

ARXIV_USER_AGENT = (
    "arxiv-mcp-server/0.5.0 "
    "(https://github.com/blazickjp/arxiv-mcp-server; research tool)"
)
# 普通网络失败使用短退避；arXiv 限流使用更长等待，避免紧密重试。
DEFAULT_RETRY_DELAYS = (3.0, 10.0, 30.0)
RATE_LIMIT_RETRY_DELAY = 60.0


class PaperNotFoundError(Exception):
    """Raised when an arXiv paper resource is not found."""


class DownloadError(Exception):
    """Raised when a download fails after retries."""

    def __init__(self, message: str, attempts: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.attempts = attempts or []


class HtmlResourceExtractor(HTMLParser):
    """Collect same-paper HTML asset references without rewriting the HTML."""

    # 只收集 HTML 中常见的外部资源引用；保存时保留上游相对路径命名。
    RESOURCE_ATTRS = {
        "img": ("src",),
        "script": ("src",),
        "link": ("href",),
        "source": ("src", "srcset"),
    }

    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url
        self.resources: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs):
        attr_map = dict(attrs)
        if tag == "base" and attr_map.get("href"):
            self.base_url = urljoin(self.base_url, attr_map["href"])
            return
        for attr in self.RESOURCE_ATTRS.get(tag, ()):
            value = attr_map.get(attr)
            if not value:
                continue
            if attr == "srcset":
                for item in value.split(","):
                    self._add(item.strip().split(" ")[0])
            else:
                self._add(value)

    def _add(self, value: str) -> None:
        url = urljoin(self.base_url, value)
        item = (value, url)
        if item not in self.resources:
            self.resources.append(item)


def paper_dir(paper_id: str, output_path: str | None = None) -> Path:
    """新下载工具使用目录式存储：STORAGE_PATH/{paper_id}/..."""
    root = (
        Path(output_path).expanduser().resolve()
        if output_path
        else Path(settings.STORAGE_PATH)
    )
    path = root / paper_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def file_metadata(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size}


def request_bytes(
    url: str,
    *,
    timeout: float = 60.0,
    max_attempts: int = 4,
) -> tuple[bytes, str, list[dict[str, Any]]]:
    """带重试和长度校验的字节下载，避免保存半截 PDF/HTML。"""
    attempts: list[dict[str, Any]] = []
    headers = {"User-Agent": ARXIV_USER_AGENT}

    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(timeout=timeout, follow_redirects=True) as client:
                response = client.get(url, headers=headers)

            record: dict[str, Any] = {
                "attempt": attempt,
                "status_code": response.status_code,
            }
            if response.status_code == 404:
                attempts.append({**record, "error": "not_found"})
                raise PaperNotFoundError(f"Paper resource not found at {url}")

            if response.status_code in (429, 503):
                # arXiv 限流时按 Retry-After 或默认 60s 等待后再试。
                delay = _rate_limit_delay(response)
                attempts.append(
                    {**record, "error": "rate_limited", "retry_after_seconds": delay}
                )
                if attempt < max_attempts:
                    time.sleep(delay)
                    continue
                raise DownloadError(
                    f"arXiv is rate limiting downloads (HTTP {response.status_code})",
                    attempts,
                )

            response.raise_for_status()
            content = response.content
            expected = response.headers.get("content-length")
            if (
                expected is not None
                and "content-encoding" not in response.headers
                and len(content) != int(expected)
            ):
                # urllib 的 retrieval incomplete 问题在这里显式校验并重试。
                attempts.append(
                    {
                        **record,
                        "error": "incomplete",
                        "expected_bytes": int(expected),
                        "actual_bytes": len(content),
                    }
                )
                if attempt < max_attempts:
                    time.sleep(_retry_delay(attempt - 1))
                    continue
                raise DownloadError(
                    f"Incomplete download from {url}: got {len(content)} out of {expected} bytes",
                    attempts,
                )

            attempts.append({**record, "bytes": len(content)})
            return content, str(response.url), attempts

        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ) as exc:
            attempts.append(
                {"attempt": attempt, "error": type(exc).__name__, "message": str(exc)}
            )
            if attempt < max_attempts:
                time.sleep(_retry_delay(attempt - 1))
                continue
            raise DownloadError(f"Failed to download {url}: {exc}", attempts) from exc

    raise DownloadError(f"Failed to download {url}", attempts)


def write_bytes(path: Path, content: bytes) -> None:
    """先写临时文件再替换，防止失败时留下损坏的目标文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(content)
    tmp_path.replace(path)


def write_text(path: Path, content: str) -> None:
    """文本版原子写入，用于 PDF 转出的 Markdown。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def html_resource_path(asset_dir: Path, resource_url: str) -> Path | None:
    """将 HTML 资源保存到同名资源目录中，资源文件名按上游 basename 保留。"""
    resource = urlparse(resource_url)
    if resource.scheme not in {"http", "https"}:
        return None
    name = Path(resource.path).name
    return asset_dir / name if name else None


def download_html_bundle(
    paper_id: str, output_path: str | None = None
) -> dict[str, Any]:
    """下载 HTML 原文和可获取的同源资源，返回元数据而非正文。"""
    target_dir = paper_dir(paper_id, output_path)
    html_bytes, final_url, attempts = request_bytes(
        f"https://arxiv.org/html/{paper_id}", timeout=60.0
    )
    html_text = html_bytes.decode("utf-8", errors="replace")
    stem = "paper"
    html_path = target_dir / f"{stem}.html"
    asset_dir = target_dir / f"{stem}_files"

    extractor = HtmlResourceExtractor(final_url)
    extractor.feed(html_text)

    resources = []
    warnings = []
    replacements = {}
    for original_ref, resource_url in extractor.resources:
        local_path = html_resource_path(asset_dir, resource_url)
        if local_path is None:
            continue
        try:
            resource_bytes, _, _ = request_bytes(
                resource_url, timeout=60.0, max_attempts=2
            )
            write_bytes(local_path, resource_bytes)
            resources.append(file_metadata(local_path))
            replacements[original_ref] = f"{asset_dir.name}/{local_path.name}"
        except Exception as exc:
            # 资源下载失败不应让主 HTML 文件失败；用 warnings 暴露给 agent。
            warnings.append(f"Could not download resource {resource_url}: {exc}")

    write_text(html_path, _rewrite_resource_refs(html_text, replacements))

    return {
        "status": "success",
        "message": "Paper HTML downloaded",
        "paper_id": paper_id,
        "source": "html",
        "directory": str(target_dir),
        "files": {"html": file_metadata(html_path), "resources": resources},
        "attempts": attempts,
        "warnings": warnings,
    }


def download_pdf_file(
    paper_id: str, output_path: str | None = None
) -> tuple[Path, str, list[dict[str, Any]]]:
    """直接请求 arXiv PDF URL，不再使用 arxiv.Result.download_pdf/urlretrieve。"""
    target_dir = paper_dir(paper_id, output_path)
    pdf_path = target_dir / "paper.pdf"
    pdf_bytes, final_url, attempts = request_bytes(
        f"https://arxiv.org/pdf/{paper_id}", timeout=90.0
    )
    write_bytes(pdf_path, pdf_bytes)
    return pdf_path, final_url, attempts


def _html_stem(html_text: str, fallback: str) -> str:
    match = re.search(r"<title>(.*?)</title>", html_text, re.IGNORECASE | re.DOTALL)
    title = unescape(match.group(1)).strip() if match else fallback
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title)
    stem = re.sub(r"\s+", " ", stem).strip(" .")
    return stem[:160] or fallback


def _rewrite_resource_refs(html_text: str, replacements: dict[str, str]) -> str:
    for original, local in sorted(
        replacements.items(), key=lambda item: len(item[0]), reverse=True
    ):
        html_text = html_text.replace(f'"{original}"', f'"{local}"')
        html_text = html_text.replace(f"'{original}'", f"'{local}'")
    # 本地 HTML 不能保留 arXiv 的 <base>，否则 paper_files/... 会按远端路径解析。
    return re.sub(r"<base\b[^>]*>", '<base href="./"/>', html_text, flags=re.IGNORECASE)


def _retry_delay(attempt_index: int) -> float:
    return DEFAULT_RETRY_DELAYS[min(attempt_index, len(DEFAULT_RETRY_DELAYS) - 1)]


def _rate_limit_delay(response: httpx.Response) -> float:
    retry_after = response.headers.get("retry-after")
    return (
        float(retry_after)
        if retry_after and retry_after.isdigit()
        else RATE_LIMIT_RETRY_DELAY
    )
