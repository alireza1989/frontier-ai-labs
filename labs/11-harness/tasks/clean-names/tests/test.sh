#!/bin/bash
# Runs the task's pytest file and writes the reward: 1 if it passes, 0 if not. The checker's own
# packages are installed here, at pinned versions, so the agent's image does not need them.
pip install -q pytest==8.4.1 pytest-json-ctrf==0.3.5 >/dev/null 2>&1
if pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
