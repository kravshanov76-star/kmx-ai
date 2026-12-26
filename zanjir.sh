#!/bin/bash
cd ~/kmx-ai
source ~/dasturchi-agent/venv/bin/activate
while pgrep -f orgatish_katta.py > /dev/null; do sleep 30; done
python3 orgatish_token.py > orgatish_token.log 2>&1
python3 orgatish_katta2.py > orgatish_katta2.log 2>&1
