#!/usr/bin/env bash
# Dragonfly wing lattice: build the wings, run the LAMMPS stress analysis, draw the figures.
#
#   cd /mnt/d/extras/dragonfly_wing      (or wherever you unzipped it)
#   bash run_ubuntu.sh                   # all three wings: corrugated, flat, resilin (~1-2 min)
#   bash run_ubuntu.sh wing              # only one wing: wing | flat | resilin
#   REBUILD=1 bash run_ubuntu.sh         # rebuild the data files even if they exist
#   PY=/path/to/python bash run_ubuntu.sh   # choose the Python that has the LAMMPS module
#   NOINSTALL=1 bash run_ubuntu.sh       # do not pip-install missing Python packages
#
# No mpirun: LAMMPS is driven from Python (module "lammps") and the solve is one sparse
# matrix solve, so one core is enough. Output goes to ./runs/.
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"
MODE="${1:-all}"
export OMP_NUM_THREADS=1

say() { echo "== $*"; }

# ---------- 1. find a Python that can import the LAMMPS module ----------
cands=()
[[ -n "${PY:-}" ]] && cands+=("$PY")
[[ -n "${CONDA_PREFIX:-}" ]] && cands+=("$CONDA_PREFIX/bin/python")
[[ -n "${VIRTUAL_ENV:-}" ]] && cands+=("$VIRTUAL_ENV/bin/python")
LMPBIN="$(command -v lmp 2>/dev/null || true)"
[[ -n "$LMPBIN" ]] && cands+=("$(dirname "$LMPBIN")/python" "$(dirname "$LMPBIN")/python3")
cands+=("$HOME/miniforge3/bin/python" "$HOME/mambaforge/bin/python" "$HOME/miniconda3/bin/python"
        "$HOME/anaconda3/bin/python" "$HOME/lmpenv/bin/python" "$(command -v python3 2>/dev/null || true)")
PYOK=""
for p in "${cands[@]}"; do
  [[ -n "$p" && -x "$p" ]] || continue
  if "$p" -c "import lammps" 2>/dev/null; then PYOK="$p"; break; fi
done
if [[ -z "$PYOK" ]]; then
  cat <<'EOF'
ERROR: no Python here can 'import lammps' (the LAMMPS Python module).
The lmp in ~/miniforge3 comes from conda-forge, whose package also contains the Python module.
Install it into the same miniforge:
    ~/miniforge3/bin/conda install -c conda-forge lammps
or make a virtual environment with the official wheel:
    python3 -m venv ~/lmpenv && ~/lmpenv/bin/pip install lammps numpy scipy matplotlib shapely triangle
then run again (or point to it:  PY=~/lmpenv/bin/python bash run_ubuntu.sh).
EOF
  exit 1
fi
PY="$PYOK"
say "Python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"
# a pip/conda LAMMPS keeps its shared libraries next to the interpreter
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib:${LD_LIBRARY_PATH:-}"

# ---------- 2. other Python packages ----------
missing=$("$PY" - <<'EOF'
import importlib.util
print(" ".join(m for m in ("numpy", "scipy", "matplotlib", "shapely", "triangle")
               if importlib.util.find_spec(m) is None))
EOF
)
if [[ -n "$missing" ]]; then
  if [[ "${NOINSTALL:-0}" == "1" ]]; then
    echo "ERROR: missing Python packages: $missing   ->  $PY -m pip install $missing"; exit 1
  fi
  say "installing missing Python packages: $missing"
  if ! "$PY" -m pip install $missing; then
    echo "pip failed. Try:  $PY -m pip install --break-system-packages $missing"
    echo "or with conda:    conda install -c conda-forge $missing"
    exit 1
  fi
fi

# ---------- 3. LAMMPS styles this model needs ----------
"$PY" - <<'EOF'
import sys
from lammps import lammps
l = lammps(cmdargs=["-log", "none", "-screen", "none"])
need = [("bond", "harmonic/restrain", "EXTRA-MOLECULE"), ("angle", "cosine", "MOLECULE"),
        ("angle", "harmonic", "MOLECULE"), ("dihedral", "harmonic", "MOLECULE"),
        ("compute", "stress/atom", "core")]
bad = [f"{c}_style {s} (package {p})" for c, s, p in need if not l.has_style(c, s)]
print(f"== LAMMPS {l.version()}: " + ("all styles present" if not bad else "MISSING " + ", ".join(bad)))
l.close()
sys.exit(1 if bad else 0)
EOF

# ---------- 4. build and solve ----------
case "$MODE" in
  all) TAGS="wing flat resilin" ;;
  wing|flat|resilin) TAGS="$MODE" ;;
  *) echo "Unknown option '$MODE'. Use: all, wing, flat or resilin."; exit 1 ;;
esac
mkdir -p runs
cd runs
for t in $TAGS; do
  case "$t" in
    wing)    opts="" ;;               # corrugated baseline
    flat)    opts="--flat" ;;         # same veins, no corrugation
    resilin) opts="--resilin 0.02" ;; # soft resilin joints at valley veins
  esac
  if [[ ! -f "$t.data" || "${REBUILD:-0}" == "1" ]]; then
    say "building $t"
    "$PY" "$HERE/make_dragonfly_wing.py" --out "$t.data" $opts
  else
    say "$t.data exists (REBUILD=1 to rebuild)"
  fi
  say "solving $t  [$(date +%H:%M:%S)]"
  "$PY" "$HERE/wing_solve.py" --data "$t.data" --groups "${t}_groups.include" --tag "$t" | tee "${t}_summary.txt"
done

# ---------- 5. figures (need all three wings) ----------
if [[ -f wing_flap.dat && -f flat_flap.dat && -f resilin_flap.dat ]]; then
  say "figures"
  "$PY" "$HERE/make_figures.py"
else
  say "figures skipped (they need wing, flat and resilin; run 'bash run_ubuntu.sh all')"
fi

# ---------- 6. summary ----------
echo
printf "%-9s %12s %10s %12s %10s %14s\n" wing span/chord "f1 (Hz)" "tip (mm)" "twist (°)" "vM p99 (MPa)"
for t in wing flat resilin; do
  [[ -f "${t}_calibration.txt" && -f "${t}_flap.dat" ]] || continue
  r=$(awk '/ratio_span_over_chord/{print $2}' "${t}_calibration.txt")
  f=$(awk '$1=="mode" && $2==1 {print $3}' "${t}_calibration.txt")
  read -r tip tw vm < <(awk '!/^#/{a=($4<0?-$4:$4); b=($5<0?-$5:$5); if(a>A)A=a; if(b>B)B=b; if($6>C)C=$6} END{printf "%.2f %.2f %.1f\n", A, B, C}' "${t}_flap.dat")
  printf "%-9s %12s %10s %12s %10s %14s\n" "$t" "$r" "$f" "$tip" "$tw" "$vm"
done
echo
echo "Results in runs/:"
echo "  <tag>_calibration.txt   stiffness ratio and natural frequencies"
echo "  <tag>_flap.dat          per stroke phase: tip deflection, twist, peak stress"
echo "  <tag>_flap.lammpstrj    OVITO: 16 frames, colour by von_mises (MPa); xlab ylab zlab = flapping position"
echo "  <tag>_modes.lammpstrj   OVITO: first 6 vibration modes"
echo "  fig1-fig4 *.png         figures"
