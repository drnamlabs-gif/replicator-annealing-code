#!/bin/sh
# Reproduces everything (about 13 CPU minutes on one core)
cd "$(dirname "$0")" && gcc -O3 -march=native -ffast-math -o ra ra.c -lm && ./ra || exit 1
H="problem,n,budget,alg,inst,seed,best,gap,hit,evals_at_best,evals_used,cpu_s,config"
echo $H > results.csv; echo $H > scaling.csv; echo $H > ablation_shared.csv
b(){ ./ra bench $1 $2 $3 16 3 12 3 ${4:-0xfff} >> results.csv; }
b onemax 100 20000; b onemax 500 60000 0xf9d; b leadingones 50 50000; b trap5 50 100000; b maxcut 24 5000; b maxcut 100 50000; b spin2d 100 50000; b sk 64 50000; b nk 50 50000
s(){ ./ra bench onemax $1 $2 16 1 10 2 $3 >> scaling.csv; }
s 50 20000 0x783; s 100 40000 0x783; s 200 80000 0x783; s 400 160000 0x781
a(){ SHARED=1 ./ra bench $1 $2 $3 40 3 12 3 $4 >> ablation_shared.csv; }
a trap5 50 100000 0x4db; a spin2d 100 50000 0x4db; a nk 50 50000 0x4db; a maxcut 100 50000 0x499
./ra fe > fe_summary.csv
python3 analyze.py
