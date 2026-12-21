"""DASR: Diffusion-Aware Split Runtime (the end-to-end framework).

Run from the repository root (split-dllm/), or from dasr_experiments/ with PYTHONPATH=..
  python -m dasr_framework.cloud --split 4 --port 7000                 cloud server (both backends)
  python -m dasr_framework.edge --cloud 127.0.0.1:7000 --prompt "..."   edge client

Library use (edge):
  from dasr_framework.edge import DASREdge, Request
  edge = DASREdge("127.0.0.1:7000", split=4)
  out = edge.generate(Request("What is 17 * 23?"))

The framework builds on the research code in dasr_experiments/ (src/ for the protocol, caches and
split runtime, configs/ for settings) and writes its logs to dasr_experiments/outputs/.
"""
