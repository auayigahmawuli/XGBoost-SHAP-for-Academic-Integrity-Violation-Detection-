#!/bin/sh
cd /home/claude/repo
D=data/academic_integrity_records.csv
python run.py --data $D --out results_main.pkl > run_main.log 2>&1
python run.py --data $D --out results_noinfra.pkl --drop-infra --models xgb_pruned xgb_full lr > run_noinfra.log 2>&1
python run.py --data $D --out results_nopeer.pkl --drop peer_similarity_score --models xgb_pruned xgb_full lr > run_nopeer.log 2>&1
python run.py --data $D --out results_noprevflags.pkl --drop previous_flags_count --models xgb_pruned xgb_full lr > run_noprevflags.log 2>&1
python run.py --data $D --out results_noscorestd.pkl --drop score_std_across_attempts --models xgb_pruned xgb_full lr > run_noscorestd.log 2>&1
echo ALLDONE > alldone.flag
