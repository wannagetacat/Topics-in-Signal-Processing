#!/usr/bin/env bash
# CPU-only: regenerate tables/figures from saved results, build the report, and pack the source zip.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY scripts/aggregate.py > /dev/null
$PY scripts/make_tables.py
$PY scripts/plot.py
(cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null && pdfinfo main.pdf | grep Pages)
cp report/main.pdf deliverables/final_report.pdf
# self-contained source bundle (no absolute paths): report/, figures/, style
rm -rf build_src && mkdir -p build_src/report build_src/figures
cp -r report/main.tex report/references.bib report/generated report/style build_src/report/
cp figures/fig1_fid_vs_nfe.pdf figures/fig2_diagnostics.pdf figures/fig3_samples.pdf figures/author_name.pdf build_src/figures/
cat > build_src/README.txt <<'EOF'
Build: cd report && latexmk -pdf main.tex   (TeX Live; natbib, booktabs, microtype, caption)
Numbers in generated/ come from the repository's results via scripts/make_tables.py.
EOF
rm -f deliverables/final_report_source.zip
$PY -c "import shutil; shutil.make_archive('deliverables/final_report_source', 'zip', 'build_src')"
rm -rf build_src
echo "built deliverables/final_report.pdf and deliverables/final_report_source.zip"
