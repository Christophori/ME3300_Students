"""
Build the public demo site: every marimo notebook in notebooks/ becomes a page that
runs Python in the browser (WebAssembly), plus an index page listing them.

    python build.py            # build into _site/
    python build.py --serve    # build, then preview at http://localhost:8000
    python build.py --check    # lint the notebooks only
    python build.py --no-execute --serve   # quicker local preview (plots appear only once Python loads)

The GitHub Actions workflow runs this on every push to main and publishes _site/.
Course-specific text lives in site.toml; nothing in here needs editing per course.
"""

import argparse
import html
import http.server
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
OUT = ROOT / "_site"


def load_config():
    cfg = tomllib.loads((ROOT / "site.toml").read_text(encoding="utf-8"))
    listed = cfg.get("notebook", [])
    names = {n["file"] for n in listed}
    for f in sorted(NB_DIR.glob("*.py")):           # unlisted notebooks still get published
        if f.name not in names:
            listed.append({"file": f.name, "title": f.stem.replace("_", " "),
                           "lectures": "", "description": ""})
    for n in listed:
        if not (NB_DIR / n["file"]).exists():
            sys.exit(f"site.toml lists {n['file']}, but notebooks/{n['file']} does not exist")
    return cfg["site"], listed


def run(cmd):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=NB_DIR)


def check(notebooks):
    run([sys.executable, "-m", "marimo", "check", *[n["file"] for n in notebooks]])


def export(nb, execute=True):
    """One self-contained page per demo: <slug>/index.html (marimo's frontend loads from a
    CDN). --execute runs the notebook once at build time and embeds the plots, so students
    see them in a few seconds while Python is still loading in the background."""
    slug = Path(nb["file"]).stem
    (OUT / slug).mkdir(parents=True)
    run([sys.executable, "-m", "marimo", "export", "html-wasm", nb["file"],
         "-o", str(OUT / slug / "index.html"), "--single-file", "--mode", "run", "--force",
         "--execute" if execute else "--no-execute"])
    return slug


def molab_url(site, nb):
    return (f"https://molab.marimo.io/github/{site['github_owner']}/{site['github_repo']}"
            f"/blob/{site['branch']}/notebooks/{nb['file']}/wasm")


def index_page(site, cards):
    e = html.escape
    items = []
    for nb, slug in cards:
        tag = f'<span class="tag">{e(nb["lectures"])}</span>' if nb.get("lectures") else ""
        desc = f'<p>{e(nb["description"])}</p>' if nb.get("description") else ""
        items.append(f"""
    <li class="card">
      <h2>{tag}{e(nb["title"])}</h2>
      {desc}
      <p class="links"><a class="btn" href="{slug}/">Open the demo</a>
         <a class="alt" href="{e(molab_url(site, nb))}">or open in molab</a></p>
    </li>""")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(site["title"])}: interactive demos</title>
<style>
  :root {{ --gold:#F1B300; --ink:#191919; --muted:#5f5f5f; --line:#e3e3e3; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:17px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:#fafafa; }}
  header {{ background:var(--ink); color:#fff; padding:2.2rem 1.25rem 1.8rem; border-bottom:6px solid var(--gold); }}
  header div, main, footer {{ max-width:860px; margin:0 auto; }}
  header h1 {{ margin:0 0 .4rem; font-size:1.7rem; }}
  header p {{ margin:0; color:#ddd; }}
  main {{ padding:1.5rem 1.25rem; }}
  .note {{ background:#fff8e0; border-left:4px solid var(--gold); padding:.7rem 1rem; margin:0 0 1.5rem; font-size:.95rem; }}
  ul {{ list-style:none; padding:0; margin:0; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:8px; padding:1rem 1.25rem; margin-bottom:1rem; }}
  .card h2 {{ margin:0 0 .3rem; font-size:1.2rem; }}
  .card p {{ margin:.3rem 0; color:var(--muted); }}
  .tag {{ display:inline-block; background:var(--gold); color:var(--ink); font-size:.8rem; font-weight:600; border-radius:4px; padding:.05rem .45rem; margin-right:.5rem; vertical-align:2px; }}
  .links {{ margin-top:.7rem !important; }}
  .btn {{ display:inline-block; background:var(--ink); color:#fff; text-decoration:none; padding:.45rem .9rem; border-radius:5px; font-weight:600; }}
  .btn:hover {{ background:#333; }}
  .alt {{ margin-left:.8rem; color:var(--muted); font-size:.9rem; }}
  footer {{ padding:1.5rem 1.25rem 2.5rem; font-size:.85rem; color:var(--muted); border-top:1px solid var(--line); }}
</style>
</head>
<body>
<header><div>
  <h1>{e(site["title"])}</h1>
  <p>{e(site["subtitle"])}</p>
</div></header>
<main>
  <p class="note">The plots show up within a few seconds. The sliders come alive once your browser
  has finished loading Python, which takes about 20 to 40 seconds the first time and less after that.
  Use the arrows or arrow keys to move between slides. A laptop or tablet works best; on a phone the slides are very small.</p>
  <ul>{"".join(items)}
  </ul>
</main>
<footer>
  <p>{e(site["copyright"])} {e(site["license_note"])}
  See the <a href="https://github.com/{site['github_owner']}/{site['github_repo']}/blob/{site['branch']}/LICENSE">license</a>.</p>
</footer>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--check", action="store_true", help="lint notebooks and stop")
    ap.add_argument("--serve", action="store_true", help="preview at http://localhost:8000")
    ap.add_argument("--no-execute", action="store_true",
                    help="skip embedding plots (quicker local builds; needs no uv)")
    args = ap.parse_args()

    site, notebooks = load_config()
    print(f"{len(notebooks)} notebook(s): " + ", ".join(n["file"] for n in notebooks))
    check(notebooks)
    if args.check:
        return

    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    cards = [(nb, export(nb, not args.no_execute)) for nb in notebooks]
    (OUT / "index.html").write_text(index_page(site, cards), encoding="utf-8")
    (OUT / ".nojekyll").touch()                      # serve folders that start with _ as-is
    print(f"Built {len(cards)} demo(s) into {OUT}")

    if args.serve:
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=OUT, **k)
        print("Preview: http://localhost:8000  (Ctrl+C to stop)")
        http.server.ThreadingHTTPServer(("localhost", 8000), handler).serve_forever()


if __name__ == "__main__":
    main()
