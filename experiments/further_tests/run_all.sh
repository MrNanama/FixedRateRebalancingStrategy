#!/bin/bash
# evaluation of saved models (NASDAQ first), then retraining queue, then the early-window random baseline
P=$HOME/rdagent-project; T=/mnt/data/rdagent-store/further_tests; US=/mnt/data/rdagent-store/us_data_download/us_data
say(){ echo "$(date -u '+%F %T') $*" >> $T/status.log; }
ev(){ [ -f $T/STOP ] && exit 0; say "eval $1 start"
  docker run --rm --name feval --cpus 2 --memory 12g --shm-size 2g -e PYTHONUNBUFFERED=1 -v $P/.qlib_data:/root/.qlib -v $US:/us_data:ro -v $P:/p -v $T:/t -w /t local_qlib:latest python eval.py $1 2>&1 \
    | grep --line-buffered -aE '^(ROW|CHECK|SANITY|EVAL_DONE)|Error|Traceback|File "' >> $T/eval/run_$1.out
  grep -q "^EVAL_DONE $1" $T/eval/run_$1.out && say "eval $1 done" || say "eval $1 FAILED (see eval/run_$1.out)"; }
ev us; ev cn
$T/train.sh
ev early
say "ALLDONE"
