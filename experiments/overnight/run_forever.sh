#!/bin/bash
# Fresh RD-Agent fin_quant sessions until the $10 LLM spend cap or the user stops it. Stop:  touch ~/rdagent-project/overnight/STOP
P=$HOME/rdagent-project; O=$P/overnight; W=$P/RD-Agent/git_ignore_folder/RD-Agent_workspace
TOTAL_S=$((10*3600)); SESSION=2h30m; HARD_S=$((2*3600+50*60)); MIN_LEFT_S=2700
MAX_COST=10; MIN_DISK_GB=3; PRUNE_BELOW_GB=28; MAX_BARREN=6; ORIGIN='2026-11-26 00:26:53 UTC'; IDLE_S=3600
say(){ echo "$(date -u '+%F %T') $*" >> $O/status.log; }
free_gb(){ mountpoint -q $W && mountpoint -q $P/RD-Agent/pickle_cache || { echo 0; return; }; df -BG --output=avail / /mnt/data | tail -n +2 | tr -dc "0-9\n" | sort -n | head -1; }
cost(){ grep -a 'Accumulated Cost' "$1" 2>/dev/null | tail -1 | sed -E 's/.*Accumulated Cost: \$([0-9.]+).*/\1/'; }
cleanup_session(){ # $1 = process group
  kill -TERM -- -$1 2>/dev/null; sleep 10; kill -KILL -- -$1 2>/dev/null
  docker ps --filter ancestor=local_qlib:latest --format '{{.ID}} {{.Names}}' | grep -vE ' (holdout|overnight_train)$' | awk '{print $1}' | xargs -r docker stop >/dev/null 2>&1
  # remove only the exited containers created during this overnight run
  docker ps -a --filter status=exited --filter ancestor=local_qlib:latest --format '{{.ID}}' | while read id; do
    c=$(date -d "$(docker inspect -f '{{.Created}}' $id)" +%s); [ "$c" -ge "$START" ] && docker rm $id >/dev/null 2>&1; done
}
bulky(){ # regenerable intermediates written by this run (results, code, logs and mlruns are never matched)
  find $W $P/RD-Agent/pickle_cache -type f -newermt "$ORIGIN" ! -path '*/mlruns/*' \( -name combined_factors_df.parquet -o -name result.h5 -o \( -path "$P/RD-Agent/pickle_cache/*" -name '*.pkl' -size +20M \) \) "$@"; }
prune(){ # only between sessions, and only when space is getting short
  [ $(df -BG --output=avail /mnt/data | tail -1 | tr -dc 0-9) -ge $PRUNE_BELOW_GB ] && return
  local mb=$(bulky -printf '%s\n' | awk '{s+=$1} END{printf "%d", s/1e6}')
  bulky -delete 2>>$O/runner.out
  say "pruned ${mb} MB of intermediates from finished sessions, free now $(free_gb)G"
}
record(){ # append new backtests; returns count in $NEW, sets $BAD on implausible output
  NEW=0
  for f in $(find $W -mindepth 2 -maxdepth 2 -name qlib_res.csv -newer $O/marker); do
    d=$(dirname $f); id=$(basename $d)
    grep -q "$id" $O/summary.tsv && continue
    row=$(awk -F, '{v[$1]=$2} END{printf "%.4f\t%.4f\t%.3f\t%.4f\t%.4f", v["IC"], v["Rank IC"], v["1day.excess_return_with_cost.information_ratio"], v["1day.excess_return_with_cost.annualized_return"], v["1day.excess_return_with_cost.max_drawdown"]}' $f)
    conf=$(cat $d/logs/*.log 2>/dev/null | grep -aoE 'qrun [A-Za-z0-9_]+\.yaml' | tail -1 | awk '{print $2}')
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u -r $f '+%F %T')" "$1" "$id" "$conf" "$row" >> $O/summary.tsv
    echo "$row" | awk -F'\t' '{exit !($1>0.12 || $3>3)}' && BAD="implausibly good backtest (possible look-ahead) in $id: IC/RankIC/IR = $row"
  done
  NEW=$(awk -F'\t' -v s="$1" '$2==s' $O/summary.tsv | wc -l)
  # 2021+ data is the holdout: no backtest may extend past 2020-08-01
  leak=$(find $W -name 'docker_execution_*.log' -newer $O/marker -exec grep -ahoE "'test_end': '[^']*'" {} + | grep -v "2020-08-01" | head -1)
  [ -n "$leak" ] && BAD="backtest used a different test_end: $leak"
}
source $HOME/miniconda3/etc/profile.d/conda.sh; conda activate rdagent
START=$(date -d "$ORIGIN" +%s); touch $O/marker
[ -f $O/summary.tsv ] || printf 'finished_utc\tsession\tworkspace\tconfig\tIC\tRankIC\texcess_IR_net\texcess_ann_net\texcess_mdd_net\n' > $O/summary.tsv
say "restart: no time limit, LLM cap \$$MAX_COST total (\$1.183 already spent)"
spent=1.183; n=4; barren=0; STOP=""
while [ -z "$STOP" ]; do
  [ -f $O/STOP ] && { STOP="STOP file present"; break; }
  prune
  [ $(free_gb) -lt $MIN_DISK_GB ] && { STOP="low disk $(free_gb)G even after pruning"; break; }
  n=$((n+1)); log=$O/session_$n.log; dur=$SESSION; hard=$HARD_S
  say "session $n start (fresh, $dur)"; t0=$(date +%s); BAD=""
  ( cd $P/RD-Agent && exec setsid rdagent fin_quant --loop-n 100 --all-duration $dur > $log 2>&1 < /dev/null ) & pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 60
    record s$n
    c=$(cost $log); total=$(awk -v a=$spent -v b=${c:-0} 'BEGIN{printf "%.3f",a+b}')
    [ -n "$BAD" ] && STOP="$BAD"
    awk -v t=$total -v m=$MAX_COST 'BEGIN{exit !(t>=m)}' && STOP="LLM spend cap reached (\$$total)"
    [ -z "$STOP" ] && [ $(free_gb) -lt $MIN_DISK_GB ] && { say "session $n low disk $(free_gb)G, ending it to prune"; break; }
    grep -aqE 'insufficient_quota|invalid_api_key|AuthenticationError|no credits remaining' $log && STOP="API key or quota error"
    [ -f $O/STOP ] && STOP="STOP file present"
    [ -n "$STOP" ] && break
    [ $(( $(date +%s) - t0 )) -ge $hard ] && { say "session $n hit hard time limit"; break; }
    [ $(( $(date +%s) - $(stat -c %Y $log) )) -ge $IDLE_S ] && { say "session $n idle ${IDLE_S}s, restarting"; break; }
  done
  rc=running; kill -0 $pid 2>/dev/null || { wait $pid; rc=$?; }
  cleanup_session $pid; record s$n; [ -z "$STOP" ] && [ -n "$BAD" ] && STOP="$BAD"
  c=$(cost $log); spent=$(awk -v a=$spent -v b=${c:-0} 'BEGIN{printf "%.3f",a+b}')
  el=$(( $(date +%s) - t0 )); say "session $n end rc=$rc after ${el}s, new backtests=$NEW, LLM total=\$$spent, disk=$(free_gb)G"
  [ "$NEW" -eq 0 ] && barren=$((barren+1)) || barren=0
  [ -z "$STOP" ] && [ $barren -ge $MAX_BARREN ] && STOP="$MAX_BARREN sessions in a row produced no backtest"
  [ -z "$STOP" ] && [ $barren -gt 0 ] && sleep 300
done
say "ALL STOPPED: $STOP; sessions=$n, LLM total=\$$spent"
