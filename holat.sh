#!/bin/bash
cd ~/kmx-ai
echo "=== KMX-AI holati ==="
tail -1 orgatish.log 2>/dev/null
tail -1 orgatish_token.log 2>/dev/null
tail -1 orgatish_katta2.log 2>/dev/null
ls -lh *.pt 2>/dev/null
curl -s http://127.0.0.1:5001 || echo "API ochiq emas"
echo
