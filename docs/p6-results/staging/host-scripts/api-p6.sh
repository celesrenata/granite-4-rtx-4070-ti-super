#!/usr/bin/env bash
# The staged P6 frontend (git archive of the p6 commit) with the production API Python env (has regex). Staging only.
export PYTHONNOUSERSITE=true PYTHONPATH="${P6_SRC:?P6_SRC (staged src dir)}"
exec /nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3 -m frontend.api "$@"
