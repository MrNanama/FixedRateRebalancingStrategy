#!/bin/bash
# Overnight training that needs no LLM. Nothing after 2023-12-31 is ever loaded (2024+ stays sealed).
# Stop early:  touch ~/rdagent-project/overnight/STOP ; docker stop overnight_train
P=$HOME/rdagent-project; O=$P/overnight; T=$O/train; W=$P/RD-Agent/git_ignore_folder/RD-Agent_workspace
DEADLINE=$(date -d '2026-11-26 10:20 UTC' +%s); MIN_DISK_GB=3
say(){ echo "$(date -u '+%F %T') [train] $*" >> $O/status.log; }
M_LSTM=$(ls -d $W/53920ccd*); M_ATTN=$(ls -d $W/6df0591e*); M_L32=$(ls -d $W/c3aedf06*); M_LGB=$(ls -d $W/01a0177b*)
LOG=$M_LSTM/logs/docker_execution_20261125_080821.log
FN="$(grep -o "'feature_names': \"[^\"]*\"" $LOG | head -1 | sed "s/'feature_names': \"//; s/\"$//")"
FE="$(grep -o "'feature_expressions': \"[^\"]*\"" $LOG | head -1 | sed "s/'feature_expressions': \"//; s/\"$//")"
ORIG="2008-01-01 2014-12-31 2015-01-01 2016-12-31 2017-01-01 2020-08-01"
declare -A WIN=( [wf2021]="2012-01-01 2018-12-31 2019-01-01 2020-12-31 2021-01-01 2021-12-31"
                 [wf2022]="2013-01-01 2019-12-31 2020-01-01 2021-12-31 2022-01-01 2022-12-31"
                 [wf2023]="2014-01-01 2020-12-31 2021-01-01 2022-12-31 2023-01-01 2023-12-31" )
fails=0
run(){ # name source_workspace conf seed(or -) dates...
  local name=$1 src=$2 conf=$3 seed=$4; shift 4
  [ -f $O/STOP ] && { say "stopping: STOP file"; exit 0; }
  [ $(( DEADLINE - $(date +%s) )) -lt 1500 ] && { say "ALL STOPPED: time budget used"; exit 0; }
  local free=$(mountpoint -q $W && df -BG --output=avail / /mnt/data | tail -n +2 | tr -dc "0-9\n" | sort -n | head -1); [ -n "$free" ] || free=0; [ $free -lt $MIN_DISK_GB ] && { say "ALL STOPPED: low disk ${free}G"; exit 0; }
  local d=$T/$name; [ -f $d/qlib_res.csv ] && return
  [[ "$6" > "2023-12-31" ]] && { say "ALL STOPPED: refusing test_end $6"; exit 1; }
  mkdir -p $d; cp $src/$conf $d/; cp $M_LSTM/read_exp_res.py $d/
  if [ "$seed" != - ]; then
    { printf 'import os, random\nimport numpy as np\nimport torch\n_SEED = %s\nrandom.seed(_SEED); np.random.seed(_SEED); torch.manual_seed(_SEED)\n' $seed; cat $src/model.py; } > $d/model.py
  fi
  say "$name start"
  docker run --rm --name overnight_train --cpus 4 --memory 12g --shm-size 4g \
    -v $P/.qlib_data:/root/.qlib -v $d:/workspace/qlib_workspace -w /workspace/qlib_workspace -e PYTHONPATH=./ \
    -e train_start=$1 -e train_end=$2 -e valid_start=$3 -e valid_end=$4 -e test_start=$5 -e test_end=$6 \
    -e dataset_cls=TSDatasetH -e step_len=20 -e num_timesteps=20 -e n_epochs=100 -e lr=1e-3 -e early_stop=10 -e batch_size=128 -e weight_decay=0.0001 \
    -e feature_names="$FN" -e feature_expressions="$FE" local_qlib:latest /bin/sh -c "timeout 3600 qrun $conf && python read_exp_res.py" > $d.log 2>&1
  local rc=$?
  if [ -f $d/qlib_res.csv ]; then
    fails=0
    local row=$(awk -F, '{v[$1]=$2} END{printf "%.4f\t%.4f\t%.3f\t%.4f\t%.4f", v["IC"], v["Rank IC"], v["1day.excess_return_with_cost.information_ratio"], v["1day.excess_return_with_cost.annualized_return"], v["1day.excess_return_with_cost.max_drawdown"]}' $d/qlib_res.csv)
    printf '%s\t%s\t%s\n' "$(date -u '+%F %T')" "$name" "$row" >> $O/train_results.tsv
    say "$name done: IC/RankIC/IR/ann/mdd = $row"
    echo "$row" | awk -F'\t' '{exit !($1>0.12 || $3>3.5)}' && { say "ALL STOPPED: implausibly good result in $name (check for look-ahead)"; exit 1; }
  else
    fails=$((fails+1)); say "$name FAILED rc=$rc (see $d.log)"
    [ $fails -ge 3 ] && { say "ALL STOPPED: three failures in a row"; exit 1; }
  fi
}
[ -f $O/train_results.tsv ] || printf 'finished_utc\trun\tIC\tRankIC\texcess_IR_net\texcess_ann_net\texcess_mdd_net\n' > $O/train_results.tsv
say "waiting for holdout run to finish"
while docker ps -q --filter 'name=^holdout$' | grep -q .; do sleep 30; done
# LightGBM baseline retrained per window (comparator)
for w in wf2021 wf2022 wf2023; do run lgbm_$w $M_LGB conf_baseline.yaml - ${WIN[$w]}; done
# round robin so coverage stays balanced whenever this stops
for s in $(seq 1 30); do
  for w in wf2021 wf2022 wf2023; do run lstm_${w}_s$s $M_LSTM conf_baseline_factors_model.yaml $s ${WIN[$w]}; done
  run attn_orig_s$s $M_ATTN conf_baseline_factors_model.yaml $s $ORIG
  run lstm32_orig_s$s $M_L32 conf_baseline_factors_model.yaml $s $ORIG
done
say "ALL STOPPED: queue finished"
