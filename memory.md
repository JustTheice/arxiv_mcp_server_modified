# 项目历史

## 2026-05-06 - 拆分论文下载工具

- 新增两个 MCP tool：
  - `download_paper_html`：下载 arXiv HTML 版本，保存为 `STORAGE_PATH/{paper_id}/paper.html` 和 `paper_files/`。
  - `download_paper_pdf`：下载 PDF，并支持 `to_md` 参数控制是否生成 `paper.md`。
- 保留旧 `download_paper` 作为 deprecated 兼容入口，继续生成平铺的 `STORAGE_PATH/{paper_id}.md`，兼容 `read_paper`。
- 将下载实现抽到 `src/arxiv_mcp_server/tools/downloaders.py`，包括 HTTP 重试、限流等待、长度校验和原子写入。
- 修复 HTML 本地资源问题：正确处理 arXiv 页面 `<base>`，并将本地 HTML 的 `<base>` 改为 `./`，保证 `paper_files/x1.png` 等资源可显示。
- 真实验证：
  - `2604.18995`：PDF 下载和转 Markdown 成功。
  - `2505.22618`：HTML 从空目录下载成功，生成 `paper.html`、`paper_files/`，资源数 20，无 warning。
- 测试结果：`pytest tests/tools/test_download.py` 16 passed；全量 `pytest` 90 passed。

