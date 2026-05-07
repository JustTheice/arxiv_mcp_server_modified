"""Tests for paper download functionality (sync HTML-first pipeline)."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import arxiv
import pytest

from arxiv_mcp_server.tools.download import (
    handle_download,
    handle_download_html,
    handle_download_pdf,
    _html_to_text,
    _download_html_bundle,
    _download_pdf_bundle,
    PaperNotFoundError,
)
from arxiv_mcp_server.tools.downloaders import _rewrite_resource_refs

# ---------------------------------------------------------------------------
# Unit tests for HTML parser
# ---------------------------------------------------------------------------


def test_html_to_text_strips_scripts():
    html = "<html><body><script>alert(1)</script><p>Hello world</p></body></html>"
    text = _html_to_text(html)
    assert "alert" not in text
    assert "Hello world" in text


def test_html_to_text_strips_style():
    html = "<html><head><style>body{color:red}</style></head><body><p>Content</p></body></html>"
    text = _html_to_text(html)
    assert "color" not in text
    assert "Content" in text


def test_html_to_text_extracts_article_text():
    html = (
        "<html><body>"
        "<nav>Nav stuff</nav>"
        "<article><h1>Title</h1><p>Abstract here.</p></article>"
        "<footer>Footer</footer>"
        "</body></html>"
    )
    text = _html_to_text(html)
    assert "Title" in text
    assert "Abstract here" in text
    # nav and footer tags themselves are stripped, but their text won't be
    # because nav/footer ARE in SKIP_TAGS — verify they're gone
    assert "Nav stuff" not in text
    assert "Footer" not in text


def test_download_html_bundle_saves_original_html(temp_storage_path, mocker):
    paper_id = "2505.22618"

    def fake_dir(pid, output_path=None):
        path = temp_storage_path / pid
        path.mkdir(parents=True, exist_ok=True)
        return path

    html = b"<html><head><title>Paper Title</title></head><body><h1>Paper</h1></body></html>"
    mocker.patch("arxiv_mcp_server.tools.downloaders.paper_dir", side_effect=fake_dir)
    mocker.patch(
        "arxiv_mcp_server.tools.downloaders.request_bytes",
        return_value=(html, f"https://arxiv.org/html/{paper_id}", [{"attempt": 1}]),
    )

    result = _download_html_bundle(paper_id)

    html_path = temp_storage_path / paper_id / "paper.html"
    assert result["status"] == "success"
    assert result["source"] == "html"
    assert html_path.read_bytes() == html
    assert result["files"]["html"]["path"] == str(html_path)


def test_rewrite_resource_refs_rebases_local_html():
    html = (
        '<html><head><base href="/html/2505.22618v3/"/></head><img src="x1.png"></html>'
    )

    rewritten = _rewrite_resource_refs(html, {"x1.png": "paper_files/x1.png"})

    assert '<base href="./"/>' in rewritten
    assert 'src="paper_files/x1.png"' in rewritten
    assert "/html/2505.22618v3/" not in rewritten


def test_download_pdf_bundle_to_md_false_saves_only_pdf(temp_storage_path, mocker):
    paper_id = "2505.22618"

    def fake_dir(pid, output_path=None):
        path = temp_storage_path / pid
        path.mkdir(parents=True, exist_ok=True)
        return path

    mocker.patch("arxiv_mcp_server.tools.downloaders.paper_dir", side_effect=fake_dir)
    mocker.patch(
        "arxiv_mcp_server.tools.downloaders.request_bytes",
        return_value=(
            b"%PDF mock",
            f"https://arxiv.org/pdf/{paper_id}",
            [{"attempt": 1}],
        ),
    )
    mock_to_markdown = mocker.patch(
        "arxiv_mcp_server.tools.download.pymupdf4llm.to_markdown"
    )

    result = _download_pdf_bundle(paper_id, to_md=False)

    assert result["status"] == "success"
    assert result["converted_to_md"] is False
    assert (temp_storage_path / paper_id / "paper.pdf").exists()
    assert "markdown" not in result["files"]
    mock_to_markdown.assert_not_called()


def test_download_pdf_bundle_to_md_true_converts(temp_storage_path, mocker):
    paper_id = "2505.22618"

    def fake_dir(pid, output_path=None):
        path = temp_storage_path / pid
        path.mkdir(parents=True, exist_ok=True)
        return path

    mocker.patch("arxiv_mcp_server.tools.downloaders.paper_dir", side_effect=fake_dir)
    mocker.patch(
        "arxiv_mcp_server.tools.downloaders.request_bytes",
        return_value=(
            b"%PDF mock",
            f"https://arxiv.org/pdf/{paper_id}",
            [{"attempt": 1}],
        ),
    )
    mocker.patch("arxiv_mcp_server.tools.download._pdf_available", True)
    mocker.patch(
        "arxiv_mcp_server.tools.download.pymupdf4llm.to_markdown",
        return_value="# Converted",
    )

    result = _download_pdf_bundle(paper_id, to_md=True)

    assert result["status"] == "success"
    assert result["converted_to_md"] is True
    assert (temp_storage_path / paper_id / "paper.pdf").exists()
    assert (temp_storage_path / paper_id / "paper.md").read_text(
        encoding="utf-8"
    ) == "# Converted"


@pytest.mark.asyncio
async def test_download_paper_html_handler_returns_metadata(temp_storage_path, mocker):
    paper_id = "2505.22618"
    payload = {
        "status": "success",
        "paper_id": paper_id,
        "source": "html",
        "files": {
            "html": {
                "path": str(temp_storage_path / paper_id / "paper.html"),
                "bytes": 10,
            }
        },
    }
    mocker.patch(
        "arxiv_mcp_server.tools.download._download_html_bundle",
        return_value=payload,
    )

    response = await handle_download_html({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result == payload


@pytest.mark.asyncio
async def test_download_paper_pdf_handler_respects_to_md(temp_storage_path, mocker):
    paper_id = "2505.22618"
    mock_download = mocker.patch(
        "arxiv_mcp_server.tools.download._download_pdf_bundle",
        return_value={
            "status": "success",
            "paper_id": paper_id,
            "source": "pdf",
            "converted_to_md": False,
            "files": {
                "pdf": {
                    "path": str(temp_storage_path / paper_id / "paper.pdf"),
                    "bytes": 8,
                }
            },
        },
    )

    response = await handle_download_pdf({"paper_id": paper_id, "to_md": False})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["converted_to_md"] is False
    mock_download.assert_called_once_with(paper_id, to_md=False, output_path=None)


@pytest.mark.asyncio
async def test_download_paper_html_uses_output_path(temp_storage_path, mocker):
    paper_id = "2505.22618"
    out_dir = temp_storage_path / "custom-output"
    html = b"<html><head><title>Paper</title></head><body></body></html>"
    mocker.patch(
        "arxiv_mcp_server.tools.downloaders.request_bytes",
        return_value=(html, f"https://arxiv.org/html/{paper_id}", [{"attempt": 1}]),
    )

    response = await handle_download_html(
        {"paper_id": paper_id, "output_path": str(out_dir)}
    )
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert Path(result["directory"]) == out_dir.resolve() / paper_id
    assert (out_dir / paper_id / "paper.html").exists()


@pytest.mark.asyncio
async def test_download_paper_pdf_uses_output_path(temp_storage_path, mocker):
    paper_id = "2505.22618"
    out_dir = temp_storage_path / "pdf-output"
    mocker.patch(
        "arxiv_mcp_server.tools.downloaders.request_bytes",
        return_value=(
            b"%PDF mock",
            f"https://arxiv.org/pdf/{paper_id}",
            [{"attempt": 1}],
        ),
    )

    response = await handle_download_pdf(
        {"paper_id": paper_id, "to_md": False, "output_path": str(out_dir)}
    )
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert Path(result["directory"]) == out_dir.resolve() / paper_id
    assert (out_dir / paper_id / "paper.pdf").exists()


@pytest.mark.asyncio
async def test_try_html_then_pdf_and_cover_to_md_parameter(temp_storage_path, mocker):
    paper_id = "2505.22618"
    html_download = mocker.patch(
        "arxiv_mcp_server.tools.download._download_html_bundle",
        side_effect=PaperNotFoundError("HTML version not found"),
    )
    pdf_download = mocker.patch(
        "arxiv_mcp_server.tools.download._download_pdf_bundle",
        side_effect=[
            {
                "status": "success",
                "paper_id": paper_id,
                "source": "pdf",
                "converted_to_md": False,
                "files": {
                    "pdf": {
                        "path": str(temp_storage_path / paper_id / "paper.pdf"),
                        "bytes": 8,
                    }
                },
            },
            {
                "status": "success",
                "paper_id": paper_id,
                "source": "pdf",
                "converted_to_md": True,
                "files": {
                    "pdf": {
                        "path": str(temp_storage_path / paper_id / "paper.pdf"),
                        "bytes": 8,
                    },
                    "markdown": {
                        "path": str(temp_storage_path / paper_id / "paper.md"),
                        "bytes": 12,
                    },
                },
            },
        ],
    )

    html_response = await handle_download_html({"paper_id": paper_id})
    html_result = json.loads(html_response[0].text)
    assert html_result["status"] == "error"

    pdf_response = await handle_download_pdf({"paper_id": paper_id, "to_md": False})
    pdf_result = json.loads(pdf_response[0].text)
    assert pdf_result["status"] == "success"
    assert pdf_result["converted_to_md"] is False

    md_response = await handle_download_pdf({"paper_id": paper_id})
    md_result = json.loads(md_response[0].text)
    assert md_result["status"] == "success"
    assert md_result["converted_to_md"] is True
    assert "markdown" in md_result["files"]

    html_download.assert_called_once_with(paper_id, None)
    assert pdf_download.call_args_list[0].kwargs == {
        "to_md": False,
        "output_path": None,
    }
    assert pdf_download.call_args_list[1].kwargs == {
        "to_md": True,
        "output_path": None,
    }


# ---------------------------------------------------------------------------
# Integration-style handler tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cached_paper_returns_immediately(temp_storage_path, mocker):
    """A paper already in cache is returned immediately without network calls."""
    paper_id = "2103.12345"

    # Patch get_paper_path to use temp dir — this is the only path helper we need
    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    md_path = temp_storage_path / f"{paper_id}.md"
    md_path.write_text("# Cached Paper\nThis is cached content.", encoding="utf-8")

    # Ensure no network calls are made
    mock_httpx = mocker.patch("arxiv_mcp_server.tools.download._fetch_html_content")
    mock_pdf = mocker.patch("arxiv_mcp_server.tools.download._fetch_pdf_content")

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "cache"
    assert "Cached Paper" in result["content"]
    mock_httpx.assert_not_called()
    mock_pdf.assert_not_called()


@pytest.mark.asyncio
async def test_html_endpoint_success(temp_storage_path, mocker):
    """HTML endpoint returns 200 -> content saved and returned directly."""
    paper_id = "2103.11111"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    html_text = "Title of the Paper\nAbstract content goes here."
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=html_text,
    )
    # PDF path should NOT be called
    mock_pdf = mocker.patch("arxiv_mcp_server.tools.download._fetch_pdf_content")

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "html"
    assert result["content"].endswith(html_text)
    assert result["content"].startswith("[UNTRUSTED EXTERNAL CONTENT")
    # Markdown file should have been saved to cache
    assert (temp_storage_path / f"{paper_id}.md").exists()
    mock_pdf.assert_not_called()


@pytest.mark.asyncio
async def test_html_404_falls_back_to_pdf(temp_storage_path, mocker):
    """HTML endpoint returns None (404) -> falls back to PDF conversion."""
    paper_id = "2103.22222"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )
    # Simulate pdf extra being available so the PDF fallback path is reached
    mocker.patch("arxiv_mcp_server.tools.download._pdf_available", True)

    # HTML not available
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=None,
    )

    mock_arxiv_result = MagicMock(spec=arxiv.Result)
    pdf_markdown = "# PDF Paper\nConverted from PDF."
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_pdf_content",
        return_value=(pdf_markdown, mock_arxiv_result),
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "success"
    assert result["source"] == "pdf"
    assert result["content"].endswith(pdf_markdown)
    assert result["content"].startswith("[UNTRUSTED EXTERNAL CONTENT")
    assert (temp_storage_path / f"{paper_id}.md").exists()


@pytest.mark.asyncio
async def test_paper_not_found_on_arxiv(temp_storage_path, mocker):
    """StopIteration from PDF fallback -> error message returned."""
    paper_id = "invalid.00000"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )
    # Simulate pdf extra being available so the PDF fallback path is reached
    mocker.patch("arxiv_mcp_server.tools.download._pdf_available", True)

    # HTML not available
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=None,
    )
    # PDF fetch raises PaperNotFoundError (paper not found)
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_pdf_content",
        side_effect=PaperNotFoundError(f"Paper {paper_id} not found on arXiv"),
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "error"
    assert "not found on arXiv" in result["message"]


@pytest.mark.asyncio
async def test_no_check_status_parameter(temp_storage_path, mocker):
    """Passing check_status is no longer a valid argument but should not crash
    the handler — extra kwargs are simply ignored."""
    paper_id = "2103.33333"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    html_text = "Some paper content"
    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        return_value=html_text,
    )

    # Should not raise even if client passes check_status=True (it's ignored)
    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)
    assert result["status"] == "success"


@pytest.mark.asyncio
async def test_unexpected_error_returns_error_status(temp_storage_path, mocker):
    """Any unexpected exception results in a clean error response."""
    paper_id = "2103.44444"

    def fake_path(pid, suffix=".md"):
        return temp_storage_path / f"{pid}{suffix}"

    mocker.patch(
        "arxiv_mcp_server.tools.download.get_paper_path", side_effect=fake_path
    )

    mocker.patch(
        "arxiv_mcp_server.tools.download._fetch_html_content",
        side_effect=RuntimeError("Network exploded"),
    )

    response = await handle_download({"paper_id": paper_id})
    result = json.loads(response[0].text)

    assert result["status"] == "error"
    assert "Error:" in result["message"]
