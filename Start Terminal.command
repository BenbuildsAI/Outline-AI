#!/bin/zsh
cd "${0:A:h}"
exec "./mlx-env/bin/python" -B planner.py
