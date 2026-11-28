#!/bin/bash
# runs queue.txt in order. Stop:  touch ~/rdagent-project/further_tests/STOP ; docker stop ftrain
P=$HOME/rdagent-project; T=/mnt/data/rdagent-store/further_tests; US=/mnt/data/rdagent-store/us_data_download/us_data
say(){ echo "$(date -u '+%F %T') $*" >> $T/status.log; }
fails=0
for name in $(cat $T/queue.txt); do
  d=$T/jobs/$name; [ -f $d/qlib_res.csv ] && continue
  [ -f $T/STOP ] && { say "train stopped by STOP file"; exit 0; }
  [ $(df -BG --output=avail /mnt/data | tail -1 | tr -dc 0-9) -lt 3 ] && { say "train stopped: low disk"; exit 1; }
  say "$name start"
  docker run --rm --name ftrain --cpus 4 --memory 12g --shm-size 4g -v $P/.qlib_data:/root/.qlib -v $US:/us_data:ro -v $d:/workspace/qlib_workspace \
    -w /workspace/qlib_workspace -e PYTHONPATH=./ --env-file $d/env.list local_qlib:latest /bin/sh -c "timeout 5400 qrun conf.yaml && python read_exp_res.py" > $d.log 2>&1
  rc=$?
  if [ -f $d/qlib_res.csv ]; then
    fails=0
    row=$(awk -F, '{x[$1]=$2} END{printf "%.4f\t%.4f\t%.3f\t%.4f\t%.4f", x["IC"], x["Rank IC"], x["1day.excess_return_with_cost.information_ratio"], x["1day.excess_return_with_cost.annualized_return"], x["1day.excess_return_with_cost.max_drawdown"]}' $d/qlib_res.csv)
    printf '%s\t%s\n' "$(echo $name | sed 's/__/\t/g')" "$row" >> $T/results.tsv; say "$name done: IC/RankIC/IR/ann/mdd = $row"
  else
    fails=$((fails+1)); say "$name FAILED rc=$rc (see jobs/$name.log)"; [ $fails -ge 4 ] && { say "train stopped: four failures in a row"; exit 1; }
  fi
done
say "TRAIN_DONE"
