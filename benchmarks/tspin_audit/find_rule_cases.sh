# Positions on which switching one rule of A1 off loses units (to choose the test cases from): one output per switch bit.
cd "$(dirname "$0")"
for b in 4 1 2 8 16 32; do
  most=5; [ $b = 4 ] && most=2
  TSPIN_CORE_MASK=4032 TSPIN_CORE_BUILD=build-a1t powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "Set-Location '$(pwd -W)'; .\run_core.ps1 6 0 0 rules-find states-100.tsv rule-find-$b.tsv rule-find-$b-plans.jsonl $most $b" 2>&1 | tail -1
done
