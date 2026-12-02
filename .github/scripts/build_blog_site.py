"""Build a polished static HTML site for GitHub Pages from reports/blog.md."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil

import markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "reports"
APP_URL = "https://jcuartasl-rna202602-transmart-appstreamlit-app-i0yx0k.streamlit.app"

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
      --bg: #f8fafc;
      --surface: #ffffff;
      --fg: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0d9488;
      --accent-soft: rgba(13, 148, 136, 0.12);
      --link: #0284c7;
      --shadow: 0 4px 20px rgba(15, 23, 42, 0.06);
    }}
    html[data-theme="dark"] {{
      --bg: #0b1120;
      --surface: #111827;
      --fg: #e2e8f0;
      --muted: #94a3b8;
      --border: #1e293b;
      --accent: #14b8a6;
      --accent-soft: rgba(20, 184, 166, 0.14);
      --link: #38bdf8;
      --shadow: 0 4px 24px rgba(0, 0, 0, 0.35);
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, Helvetica, Arial, sans-serif;
      background: var(--bg);
      color: var(--fg);
      line-height: 1.72;
      font-size: 16px;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 50;
      backdrop-filter: blur(10px);
      background: color-mix(in srgb, var(--surface) 88%, transparent);
      border-bottom: 1px solid var(--border);
    }}
    .topbar-inner {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 0.7rem 1.25rem;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
    }}
    .brand {{
      font-weight: 700;
      font-size: 0.98rem;
      color: var(--fg);
      text-decoration: none;
      display: flex;
      align-items: center;
      gap: 0.5rem;
    }}
    .top-actions {{
      display: flex;
      align-items: center;
      gap: 0.75rem;
      font-size: 0.88rem;
    }}
    .top-actions a {{
      color: var(--muted);
      text-decoration: none;
      font-weight: 500;
    }}
    .top-actions a:hover {{ color: var(--accent); }}
    .theme-btn {{
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid color-mix(in srgb, var(--accent) 40%, transparent);
      border-radius: 999px;
      padding: 0.3rem 0.75rem;
      font-size: 0.82rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .hero {{
      background: linear-gradient(135deg, #0f2942 0%, #134e4a 100%);
      color: #f8fafc;
      padding: 2.75rem 1.25rem 2.5rem;
      border-bottom: 4px solid #14b8a6;
    }}
    .hero-inner {{
      max-width: 1220px;
      margin: 0 auto;
    }}
    .hero-pill {{
      display: inline-block;
      background: rgba(20, 184, 166, 0.2);
      border: 1px solid rgba(94, 234, 212, 0.45);
      color: #99f6e4;
      font-size: 0.78rem;
      font-weight: 600;
      padding: 0.22rem 0.7rem;
      border-radius: 999px;
      margin-bottom: 0.85rem;
      letter-spacing: 0.02em;
    }}
    .hero h1 {{
      margin: 0 0 0.65rem 0;
      font-size: clamp(1.7rem, 3vw, 2.4rem);
      line-height: 1.2;
      color: #ffffff;
      border: 0;
      padding: 0;
    }}
    .hero p {{
      margin: 0;
      max-width: 780px;
      color: #cbd5e1;
      font-size: 1.02rem;
    }}
    .layout {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 2rem 1.25rem 4rem;
      display: grid;
      grid-template-columns: 260px minmax(0, 1fr);
      gap: 2rem;
      align-items: start;
    }}
    .toc-sidebar {{
      position: sticky;
      top: 4.25rem;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1rem 1.1rem;
      box-shadow: var(--shadow);
      max-height: calc(100vh - 5.5rem);
      overflow-y: auto;
      font-size: 0.86rem;
    }}
    .toc-title {{
      font-weight: 700;
      font-size: 0.8rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin: 0 0 0.65rem 0;
    }}
    .toc-sidebar ul {{
      list-style: none;
      padding-left: 0;
      margin: 0;
    }}
    .toc-sidebar li {{ margin: 0.35rem 0; }}
    .toc-sidebar li ul {{
      padding-left: 0.85rem;
      border-left: 1px solid var(--border);
      margin-top: 0.25rem;
    }}
    .toc-sidebar a {{
      color: var(--muted);
      text-decoration: none;
      display: block;
      padding: 0.12rem 0;
    }}
    .toc-sidebar a:hover {{ color: var(--accent); }}
    article {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 2.1rem 2.4rem;
      box-shadow: var(--shadow);
      min-width: 0;
    }}
    article > h1:first-child {{ display: none; }}
    h2 {{
      margin-top: 2.4rem;
      margin-bottom: 0.9rem;
      padding-bottom: 0.45rem;
      border-bottom: 2px solid var(--border);
      font-size: 1.48rem;
      scroll-margin-top: 4.5rem;
    }}
    article > h2:first-of-type {{ margin-top: 0; }}
    h3 {{
      margin-top: 1.75rem;
      margin-bottom: 0.6rem;
      font-size: 1.15rem;
      color: var(--accent);
      scroll-margin-top: 4.5rem;
    }}
    a {{ color: var(--link); }}
    blockquote {{
      margin: 1.25rem 0;
      padding: 0.85rem 1.1rem;
      background: var(--accent-soft);
      border-left: 4px solid var(--accent);
      border-radius: 8px;
      color: var(--fg);
    }}
    blockquote p {{ margin: 0.25rem 0; }}
    img {{
      display: block;
      max-width: 100%;
      height: auto;
      margin: 1.5rem auto 0.6rem;
      border: 1px solid var(--border);
      border-radius: 10px;
      background: #ffffff;
      padding: 0.35rem;
      box-shadow: var(--shadow);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 1.35rem 0;
      font-size: 0.91rem;
      display: block;
      overflow-x: auto;
      border-radius: 8px;
    }}
    th, td {{
      border: 1px solid var(--border);
      padding: 0.55rem 0.8rem;
      text-align: left;
    }}
    th {{
      background: var(--bg);
      font-weight: 600;
    }}
    tr:nth-child(even) td {{
      background: color-mix(in srgb, var(--bg) 55%, transparent);
    }}
    code {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 0.12rem 0.38rem;
      font-size: 0.88em;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    hr {{
      border: 0;
      border-top: 1px solid var(--border);
      margin: 2.25rem 0;
    }}
    .video-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1.25rem;
      margin: 1.25rem 0 1.75rem;
    }}
    .video-card {{
      background: var(--bg);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    .video-frame {{
      position: relative;
      width: 100%;
      padding-top: 56.25%;
      background: #000000;
    }}
    .video-frame iframe {{
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      border: 0;
    }}
    .video-meta {{
      padding: 0.65rem 0.85rem;
      font-size: 0.88rem;
    }}
    .video-meta strong {{ display: block; color: var(--fg); }}
    .video-meta span {{ color: var(--muted); font-size: 0.82rem; }}
    .nav-pill {{
      background: var(--accent);
      color: #ffffff !important;
      padding: 0.3rem 0.78rem;
      border-radius: 999px;
      font-size: 0.82rem;
      font-weight: 600 !important;
    }}
    footer {{
      max-width: 1220px;
      margin: 0 auto;
      padding: 0 1.25rem 2.5rem;
      text-align: center;
      font-size: 0.86rem;
      color: var(--muted);
    }}
    @media (max-width: 960px) {{
      .layout {{ grid-template-columns: 1fr; }}
      .toc-sidebar {{ position: static; max-height: none; }}
      .video-grid {{ grid-template-columns: 1fr; }}
      article {{ padding: 1.4rem 1.2rem; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="#">🚌 TranSmart AI · Reporte Técnico</a>
      <div class="top-actions">
        <a class="nav-pill" href="{app_url}" target="_blank" rel="noopener">App Web</a>
        <a href="https://github.com/jcuartasl/RNA202602_TranSmart" target="_blank" rel="noopener">GitHub</a>
        <button class="theme-btn" id="themeToggle" type="button">Cambiar tema</button>
      </div>
    </div>
  </header>

  <section class="hero">
    <div class="hero-inner">
      <span class="hero-pill">UNAL · Redes Neuronales y Algoritmos Bioinspirados 2026-02</span>
      <h1>TranSmart AI — Sistema Inteligente Integrado de Transporte</h1>
      <p>
        Evaluación empírica, comparación justa contra <em>baselines</em> y despliegue integrado de
        pronóstico de demanda a 30 días, detección de conducción distractiva y recomendación turística.
      </p>
    </div>
  </section>

  <div class="layout">
    <aside class="toc-sidebar">
      <p class="toc-title">Contenido</p>
      {toc}
    </aside>
    <article>
      {body}
    </article>
  </div>

  <footer>
    TranSmart AI · Repositorio <a href="https://github.com/jcuartasl/RNA202602_TranSmart" target="_blank" rel="noopener">jcuartasl/RNA202602_TranSmart</a>
  </footer>

  <script>
    (function() {{
      const root = document.documentElement;
      const saved = localStorage.getItem("transmart-theme");
      const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
      root.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));
      document.getElementById("themeToggle").addEventListener("click", function() {{
        const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        localStorage.setItem("transmart-theme", next);
      }});
    }})();
  </script>
</body>
</html>
"""


def _extract_youtube_id(url: str) -> str | None:
    m = re.search(r"(?:youtu\.be/|youtube\.com/watch\?v=)([A-Za-z0-9_-]{6,})", url)
    return m.group(1) if m else None


def _render_video_embeds(body_html: str, md_text: str) -> str:
    """Replace the Markdown video table in Section 7 with responsive YouTube embeds."""
    rows = re.findall(
        r"^\|\s*([^|\n]+?)\s*\|\s*([^|\n]+?)\s*\|\s*(https://(?:youtu\.be|www\.youtube\.com)/\S+?)\s*\|$",
        md_text,
        flags=re.MULTILINE,
    )
    cards = []
    for title, author, url in rows:
        vid = _extract_youtube_id(url)
        if not vid:
            continue
        cards.append(
            '<div class="video-card">'
            '<div class="video-frame">'
            f'<iframe src="https://www.youtube.com/embed/{vid}" '
            f'title="{title} - {author}" loading="lazy" '
            'allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" '
            'allowfullscreen></iframe>'
            "</div>"
            f'<div class="video-meta"><strong>{title}</strong><span>{author}</span></div>'
            "</div>"
        )
    if not cards:
        return body_html
    grid_html = '<div class="video-grid">' + "".join(cards) + "</div>"
    return re.sub(
        r'(<h2 id="7-videos-del-proyecto-y-sustentacion">.*?</h2>\s*)<table>.*?</table>',
        r"\1" + grid_html,
        body_html,
        count=1,
        flags=re.DOTALL,
    )


def build_site(out_dir: Path) -> None:
    blog_md = REPORTS_DIR / "blog.md"
    if not blog_md.exists():
        raise FileNotFoundError(f"No existe {blog_md}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    md_text = blog_md.read_text(encoding="utf-8")
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={"toc": {"toc_depth": "2-3"}},
    )
    body_html = _render_video_embeds(md.convert(md_text), md_text)
    toc_html = getattr(md, "toc", "")
    (out_dir / "index.html").write_text(
        HTML_TEMPLATE.format(body=body_html, toc=toc_html, app_url=APP_URL),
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
