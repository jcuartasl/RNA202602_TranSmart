"""Build a static HTML site for GitHub Pages from reports/blog.md."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>TranSmart AI — Reporte Técnico</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {{
      delimiters: [
        {{left: '$$', right: '$$', display: true}},
        {{left: '$', right: '$', display: false}}
      ],
      throwOnError: false
    }});"></script>
  <style>
    :root {{
      --bg: #ffffff;
      --fg: #1e293b;
      --muted: #475569;
      --border: #e2e8f0;
      --card: #f8fafc;
      --accent: #0d9488;
      --link: #0369a1;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0f172a;
        --fg: #e2e8f0;
        --muted: #94a3b8;
        --border: #334155;
        --card: #1e293b;
        --accent: #14b8a6;
        --link: #38bdf8;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--fg);
      line-height: 1.65;
    }}
    main {{
      max-width: 920px;
      margin: 0 auto;
      padding: 2.25rem 1.25rem 4rem;
    }}
    h1, h2, h3 {{ line-height: 1.25; margin-top: 2rem; }}
    h1 {{
      font-size: 2rem;
      border-bottom: 3px solid var(--accent);
      padding-bottom: 0.6rem;
      margin-top: 0;
    }}
    h2 {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 0.35rem;
    }}
    a {{ color: var(--link); }}
    blockquote {{
      margin: 1.25rem 0;
      padding: 0.75rem 1rem;
      background: var(--card);
      border-left: 4px solid var(--accent);
      border-radius: 6px;
      color: var(--muted);
    }}
    img {{
      display: block;
      max-width: 100%;
      height: auto;
      margin: 1.25rem auto;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: #ffffff;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 1.25rem 0;
      font-size: 0.93rem;
      display: block;
      overflow-x: auto;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 0.5rem 0.75rem;
      text-align: left;
    }}
    th {{ background: var(--card); }}
    code {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 0.1rem 0.35rem;
      font-size: 0.9em;
    }}
    hr {{
      border: 0;
      border-top: 1px solid var(--border);
      margin: 2rem 0;
    }}
  </style>
</head>
<body>
  <main>
    {body}
  </main>
</body>
</html>
"""


def build_site(out_dir: Path) -> None:
    blog_md = REPORTS_DIR / "blog.md"
    if not blog_md.exists():
        raise FileNotFoundError(f"No existe {blog_md}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_text = blog_md.read_text(encoding="utf-8")
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
    )
    (out_dir / "index.html").write_text(
        HTML_TEMPLATE.format(body=body_html),
        encoding="utf-8",
    )

    for folder in ("figures", "m1_ops"):
        src = REPORTS_DIR / folder
        if src.exists():
            shutil.copytree(src, out_dir / folder)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="_site", help="Directorio de salida estático")
    args = parser.parse_args()
    build_site(Path(args.out))


if __name__ == "__main__":
    main()
