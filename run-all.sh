#!/bin/bash
# Reproduces every run reported in the paper. Usage: bash run-all.sh <goiener-2019.npz> <out_dir> [parallel jobs]
DATA=$1; OUT=$2; J=${3:-4}; DIR=$(cd "$(dirname "$0")" && pwd)
COMMON="--data $DATA --rounds 200 --epochs 2 --frac 0.1 --budget_rounds 6 --out $OUT"
{
for s in 0 1 2 3 4; do
  for m in fedavg_full ours heterofl fedavg_q8 fedavg_small fedavg_excl fedprox ours_no_q8 ours_no_sel ours_no_tier local local_full central; do
    echo "$COMMON --tag main --method $m --n_clients 500 --seed $s"; done
  for u in 0.1 0.2 0.3; do for m in fedavg_full ours; do
    echo "$COMMON --tag dropout --method $m --n_clients 500 --seed $s --unavail $u"; done; done
done
for s in 0 1 2; do for n in 100 250 1000 2000; do for m in fedavg_full ours local; do
  echo "$COMMON --tag scale --method $m --n_clients $n --seed $s"; done; done; done
} | xargs -P "$J" -I{} sh -c "python3 -I $DIR/flsim.py {} >> $OUT/runs.log 2>&1"
echo ALLDONE >> $OUT/runs.log
