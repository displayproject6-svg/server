#!/usr/bin/env python3
"""Start gunicorn with PORT from environment (Railway compatibility)."""
import os
import subprocess
import sys

port_str = os.environ.get("PORT", "8080")
# Handle unexpanded $PORT or invalid values
if not port_str.isdigit() or port_str in ("$PORT", ""):
    port_str = "8080"
port = int(port_str)
bind = f"0.0.0.0:{port}"
sys.exit(subprocess.call(["gunicorn", "--bind", bind, "server2:app"]))
