#!/bin/bash
# LLM training loop first; if it stops early (credits, cap, errors) the no-LLM queue fills the remaining time
cd ~/rdagent-project/overnight
./run_overnight.sh >> runner.out 2>&1
[ -f STOP ] || ./run_training.sh >> training.out 2>&1
