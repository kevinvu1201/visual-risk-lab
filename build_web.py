"""Build docs/index.html: the whole app as one static page that runs Python in the browser (stlite + Pyodide).

Usage:  python build_web.py
Then host docs/index.html anywhere static (GitHub Pages, Netlify, ...) and open it on any tablet or phone.
Re-run this script after changing any lesson so the web version picks up the changes.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).parent
STLITE = "1.13.0"
SOURCES = ["app.py", "common.py", *sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                                          for p in (ROOT / "lessons").glob("*.py"))]

files = {name: (ROOT / name).read_text(encoding="utf-8") for name in SOURCES}
files_js = json.dumps(files, ensure_ascii=False).replace("</", "<\\/")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
<title>Visual Risk Lab</title>
<meta name="claude:search" content="Interactive visual lessons in probability, statistics and machine learning with a credit-risk angle: distributions, Bayes, regression, logistic regression, decision trees, random forests, Markov chains, rating migration and PCA. Move sliders and press buttons to see each idea at work. A Streamlit app running entirely in the browser.">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build/stlite.css">
<style>
body {{margin: 0; font-family: system-ui, sans-serif;}}
#boot {{position: fixed; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;
       gap: 12px; color: #334155; text-align: center; padding: 24px;}}
#boot b {{font-size: 28px; color: #3b82f6;}}
</style>
</head>
<body>
<div id="boot"><b>Visual Risk Lab</b><span>Starting Python in your browser. The first load downloads about
40&nbsp;MB and can take a minute; later visits are faster.</span></div>
<div id="root"></div>
<script type="module">
import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build/stlite.js";
const files = {files_js};
mount({{
  requirements: ["plotly", "scikit-learn", "scipy", "pandas"],
  entrypoint: "app.py",
  files,
  streamlitConfig: {{"client.toolbarMode": "viewer", "theme.primaryColor": "#3b82f6"}},
}}, document.getElementById("root"));
new MutationObserver((_, obs) => {{
  if (document.querySelector("#root [data-testid='stAppViewContainer'], #root .stApp")) {{
    document.getElementById("boot")?.remove(); obs.disconnect();
  }}
}}).observe(document.getElementById("root"), {{childList: true, subtree: true}});
</script>
</body>
</html>
"""
out = ROOT / "docs" / "index.html"
out.parent.mkdir(exist_ok=True)
out.write_text(html, encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KB) with {len(files)} source files")
