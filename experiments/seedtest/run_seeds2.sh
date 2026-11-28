#!/bin/bash
cd ~/rdagent-project/seedtest
for n in 6 7 8 9 10 11 12 13 14 15; do
  echo "seed $n start $(date -u +%T)"
  docker run --rm --cpus 4 --memory 12g --shm-size 4g \
    -v ~/rdagent-project/.qlib_data:/root/.qlib -v ~/rdagent-project/seedtest/seed_$n:/workspace/qlib_workspace -w /workspace/qlib_workspace \
    -e PYTHONPATH=./ -e train_start=2008-01-01 -e train_end=2014-12-31 -e valid_start=2015-01-01 -e valid_end=2016-12-31 \
    -e test_start=2017-01-01 -e test_end=2020-08-01 -e dataset_cls=TSDatasetH -e step_len=20 -e num_timesteps=20 \
    -e n_epochs=100 -e lr=1e-3 -e early_stop=10 -e batch_size=128 -e weight_decay=0.0001 \
    -e feature_names="$(grep -o "'feature_names': \"[^\"]*\"" ~/rdagent-project/RD-Agent/git_ignore_folder/RD-Agent_workspace/53920ccdcde5495093201be539222b3b/logs/docker_execution_20261125_080821.log | head -1 | sed "s/'feature_names': \"//; s/\"$//")" \
    -e feature_expressions="$(grep -o "'feature_expressions': \"[^\"]*\"" ~/rdagent-project/RD-Agent/git_ignore_folder/RD-Agent_workspace/53920ccdcde5495093201be539222b3b/logs/docker_execution_20261125_080821.log | head -1 | sed "s/'feature_expressions': \"//; s/\"$//")" \
    local_qlib:latest /bin/sh -c "timeout 2700 qrun conf_baseline_factors_model.yaml && python read_exp_res.py" > log_seed_$n.txt 2>&1
  echo "seed $n done exit=$? $(date -u +%T)"
done
echo ALLDONE2
