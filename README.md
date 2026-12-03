# ME 3300 interactive demos

**Site:** https://christophori.github.io/ME3300_Students/

Interactive lecture demos for ME 3300 Engineering Measurement Systems at the University of Idaho.
Each demo is a [marimo](https://marimo.io) notebook that runs Python entirely in your web browser
(WebAssembly via Pyodide), so you don't need to install anything. Open the site, pick a demo, and
move the sliders.

The plots appear within a few seconds. The sliders come alive once your browser has loaded Python
and numpy/scipy/matplotlib (roughly 20–40 s the first time; later visits reuse the browser's cache).
A laptop or tablet works best.

To run a demo on your own machine instead: `pip install marimo`, download the `.py` from
`notebooks/`, then `marimo run <name>.py` (or `marimo edit <name>.py` to see and change the code).

See [LICENSE](LICENSE): this material is for students enrolled in ME 3300 only.

---

## For the instructor: how this repo works

```
site.toml                 course name, links, copyright, and the list of demos (the only per-course file)
notebooks/                one marimo .py per demo
notebooks/layouts/        optional slides layout per demo (<name>.slides.json)
build.py                  exports every notebook to a browser page and writes the index page
requirements.txt          pins the marimo version used to build
.github/workflows/pages.yml   on every push to main: build.py, then publish to GitHub Pages
```

You only ever commit notebooks and edit `site.toml`. GitHub builds and publishes the site
about a minute after each push (watch the **Actions** tab).

### Add a demo

1. Copy the notebook into `notebooks/` (and its `layouts/<name>.slides.json` if it uses slides).
2. Add a `[[notebook]]` block to `site.toml` with a title, lecture tag, and one-line description.
   (If you skip this, it still gets published, listed under its file name.)
3. Commit and push. Done.

Before pushing, you can preview it locally (needs Python 3.11+, marimo and uv):

```bash
pip install -r requirements.txt
python build.py --serve       # then open http://localhost:8000
# python build.py --no-execute --serve   # quicker; skips embedding the first-view plots
```

Notebook rules for the browser version: stick to packages Pyodide ships (numpy, scipy,
matplotlib, pandas and most of the scientific stack). No file paths on your own disk; use
`mo.ui.file` for uploads. Anything you put in a notebook is public, so leave answer keys out.

### Reuse for another course (ME 4640, ME 3130, ...)

1. On GitHub, open this repo's **Settings → General** and tick **Template repository** (once).
2. **Use this template → Create a new repository** (for example `ME4640_Students`).
3. In the new repo: edit `site.toml` (course, title, repo name, copyright line), edit `LICENSE`,
   delete the demos in `notebooks/`, and add your own.
4. **Settings → Pages → Source: GitHub Actions** (once per repo).

### Updating marimo

Change the version in `requirements.txt`, run `python build.py --serve` and click through the demos,
then push.
