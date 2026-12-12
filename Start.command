#!/bin/zsh
cd "${0:A:h}"
export PYTHONDONTWRITEBYTECODE=1
exec "./mlx-env/bin/python" -B server.py
