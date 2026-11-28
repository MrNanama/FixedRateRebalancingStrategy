#!/bin/bash
# Matched-seed test of the 1.27 model run (e836dc43) and the 1.37 run (6a119a63 = same model + SMA_10, RSI_14).
# Stop:  touch ~/rdagent-project/seedtest2/STOP ; docker stop seedtest2
P=$HOME/rdagent-project; T=$P/seedtest2
say(){ echo "$(date -u '+%F %T') $*" >> $T/status.log; }
fails=0
for s in $(seq 1 10); do
  for v in model factors; do
    d=$T/${v}_seed_$s; [ -f $d/qlib_res.csv ] && continue
    [ -f $T/STOP ] && { say "stopped by STOP file"; exit 0; }
    [ $(df -BG --output=avail / | tail -1 | tr -dc 0-9) -lt 3 ] && { say "stopped: low disk"; exit 1; }
    mkdir -p $d; cp $T/src_$v/{*.yaml,read_exp_res.py} $d/
    { printf 'import os, random\nimport numpy as np\nimport torch\n_SEED = %s\nrandom.seed(_SEED); np.random.seed(_SEED); torch.manual_seed(_SEED)\n' $s; cat $T/src_$v/model.py; } > $d/model.py
    extra=(); conf=conf_baseline_factors_model.yaml
    [ $v = factors ] && { conf=conf_combined_factors_sota_model.yaml; extra=(-v $T/src_factors/combined_factors_df.parquet:/workspace/qlib_workspace/combined_factors_df.parquet:ro); }
    say "${v} seed $s start"
    docker run --rm --name seedtest2 --cpus 4 --memory 12g --shm-size 4g -v $P/.qlib_data:/root/.qlib -v $d:/workspace/qlib_workspace "${extra[@]}" \
      -w /workspace/qlib_workspace -e PYTHONPATH=./ --env-file $T/env_$v.list local_qlib:latest /bin/sh -c "timeout 3600 qrun $conf && python read_exp_res.py" > $d.log 2>&1
    rc=$?
    if [ -f $d/qlib_res.csv ]; then
      fails=0
      row=$(awk -F, '{x[$1]=$2} END{printf "%.4f\t%.4f\t%.3f\t%.4f\t%.4f", x["IC"], x["Rank IC"], x["1day.excess_return_with_cost.information_ratio"], x["1day.excess_return_with_cost.annualized_return"], x["1day.excess_return_with_cost.max_drawdown"]}' $d/qlib_res.csv)
      printf '%s\t%s\t%s\n' $v $s "$row" >> $T/results.tsv; say "${v} seed $s done: IC/RankIC/IR/ann/mdd = $row"
    else
      fails=$((fails+1)); say "${v} seed $s FAILED rc=$rc (see $d.log)"; [ $fails -ge 2 ] && { say "stopped: two failures in a row"; exit 1; }
    fi
  done
done
say ALLDONE
