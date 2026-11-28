#!/bin/bash
# rolling windows: 7y train / 2y valid / 1y test; seeds 1-3. Reuses factor list from original run.
cd ~/rdagent-project/seedtest
LOG=~/rdagent-project/RD-Agent/git_ignore_folder/RD-Agent_workspace/53920ccdcde5495093201be539222b3b/logs/docker_execution_20261125_080821.log
FN="$(grep -o "'feature_names': \"[^\"]*\"" $LOG | head -1 | sed "s/'feature_names': \"//; s/\"$//")"
FE="$(grep -o "'feature_expressions': \"[^\"]*\"" $LOG | head -1 | sed "s/'feature_expressions': \"//; s/\"$//")"
# name train_start train_end valid_start valid_end test_start test_end
W=("W2 2009-01-01 2015-12-31 2016-01-01 2017-12-31 2018-01-01 2018-12-31"
   "W3 2010-01-01 2016-12-31 2017-01-01 2018-12-31 2019-01-01 2019-12-31"
   "W4 2011-01-01 2017-12-31 2018-01-01 2019-12-31 2020-01-01 2020-08-01")
for s in 1 2 3; do for w in "${W[@]}"; do
  set -- $w; d=roll_$1_s$s
  mkdir -p $d; cp seed_1/{conf_baseline_factors_model.yaml,read_exp_res.py} $d/; sed "s/^_SEED = 1/_SEED = $s/" seed_1/model.py > $d/model.py
  echo "$d start $(date -u +%T)"
  docker run --rm --cpus 4 --memory 12g --shm-size 4g -v ~/rdagent-project/.qlib_data:/root/.qlib -v ~/rdagent-project/seedtest/$d:/workspace/qlib_workspace -w /workspace/qlib_workspace \
    -e PYTHONPATH=./ -e train_start=$2 -e train_end=$3 -e valid_start=$4 -e valid_end=$5 -e test_start=$6 -e test_end=$7 \
    -e dataset_cls=TSDatasetH -e step_len=20 -e num_timesteps=20 -e n_epochs=100 -e lr=1e-3 -e early_stop=10 -e batch_size=128 -e weight_decay=0.0001 \
    -e feature_names="$FN" -e feature_expressions="$FE" local_qlib:latest /bin/sh -c "timeout 2700 qrun conf_baseline_factors_model.yaml && python read_exp_res.py" > $d.log 2>&1
  echo "$d done exit=$? $(date -u +%T)"
done; done
echo ALLDONE3
