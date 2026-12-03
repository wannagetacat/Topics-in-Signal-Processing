"""Render the Korean author name as a tiny vector PDF (TrueType font embedded, text extractable), because this
server's pdfLaTeX has no Korean support (no kotex/CJK). Used inline by report/main.tex and the proposal."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

NAME = "김시현"
ROOT = Path(__file__).resolve().parents[1]
FONT_FILE = Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc")  # WenQuanYi Zen Hei (Debian/Ubuntu fonts-wqy-zenhei)
if not FONT_FILE.exists():
    sys.exit(f"Hangul font not found: {FONT_FILE}")
font = font_manager.FontProperties(fname=str(FONT_FILE), size=10)
plt.rcParams["pdf.fonttype"] = 42
fig = plt.figure(figsize=(0.6, 0.18))
fig.text(0.5, 0.5, NAME, fontproperties=font, ha="center", va="center")
out = ROOT / "figures" / "author_name.pdf"
fig.savefig(out, bbox_inches="tight", pad_inches=0.0, transparent=True)
print("wrote", out)
