#!/bin/bash
# =============================================================================
# Phase 1 master driver. Each step caches results, so re-running is cheap.
# To force a clean redo, delete results/ or specific subdirectories.
#
# Pipeline:
#   01   find inequivalent minima (relaxation + dedup)
#  015   classify minima into symmetry orbits (= site types)
#   02   build graph of transitions BETWEEN TYPES (one rep per type-pair)
#   03   NEB on each type-representative pair
#  035   decompose composite NEB paths into elementary segments;
#        discover hidden intermediate types
#  037   re-run NEB on each elementary segment (clean single-saddle paths)
#   04   vibrations + Vineyard prefactors → harmonic-TST rates
#   05   type-resolved Boltzmann average + comparison with k_HER
#  075   H2* minima per type representative (NEP relaxation)
#   08   coupled diffusion + HER microkinetics (master-equation SS)
#   06   generate interactive Plotly dashboard
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1/11  find inequivalent minima ==="
python 01_find_minima.py

echo "=== 2/11  classify minima into types ==="
python 015_classify_sites.py

echo "=== 3/11  build type-resolved graph ==="
python 02_build_graph.py

echo "=== 4/11  NEB on type-representative pairs ==="
python 03_run_neb.py

echo "=== 5/11  decompose composite paths into elementary segments ==="
python 035_decompose_paths.py

echo "=== 6/11  NEB on each elementary segment ==="
python 037_neb_elementary.py

echo "=== 7/11  vibrations + rates ==="
python 04_vibrations.py

echo "=== 8/11  type-resolved summary ==="
python 05_summarize.py

echo "=== 9/11  H2* minima per type ==="
python 075_h2_minima.py

echo "=== 10/11 microkinetics + diffusion coupling ==="
python 08_microkinetics.py

echo "=== 11/11 visualize dashboard ==="
python 06_visualize.py

echo
echo "Done. See results/report/dashboard.html"
