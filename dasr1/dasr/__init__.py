"""DASR: diffusion-aware split runtime (the end-to-end framework).

  python -m dasr.cloud --split 4 --port 7000                 cloud server (both backends)
  python -m dasr.edge --cloud 127.0.0.1:7000 --prompt "..."   edge client

Library use (edge):
  from dasr.edge import DASREdge, Request
  edge = DASREdge("127.0.0.1:7000", split=4)
  out = edge.generate(Request("What is 17 * 23?"))
"""
