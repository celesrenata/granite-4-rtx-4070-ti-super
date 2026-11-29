#!/usr/bin/env bash
# The p5-1 frontend (src-s2, commit 381d323) with the production API Python env (has regex), for F4 only (GRANITE_ENGINE_CANCEL needs the new frontend).
export PYTHONNOUSERSITE=true PYTHONPATH=/root/p5-1-stage/src-s2
exec /nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3 -m frontend.api "$@"
