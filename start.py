"""Alias entry point — same as run.py"""
import subprocess, sys, os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "false"])
