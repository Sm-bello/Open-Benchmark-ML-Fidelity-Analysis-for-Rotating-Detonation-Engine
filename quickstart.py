"""Set up an isolated environment, run tests and reproduce the benchmark."""
import os
from pathlib import Path
import subprocess
import sys
import venv

if __name__ == '__main__':
    if sys.version_info < (3, 11):
        sys.exit('Python 3.11+ required (3.12 or 3.14 recommended)')
    root = Path(__file__).resolve().parent
    env = root / '.venv'
    python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.exists():
        venv.create(env, with_pip=True)
    def run(*args):
        subprocess.run([python, *args], cwd=root, check=True)
    run('-m', 'pip', 'install', '-r', 'requirements.txt')
    run('-m', 'unittest', 'discover')
    if len(sys.argv) == 1 or sys.argv[1:] == ['--replay']:
        run('replay.py')
    elif sys.argv[1:2] == ['--trials']:
        run('trials.py', *sys.argv[2:])
    elif sys.argv[1:] != ['--test-only']:
        run('reproduce.py', *sys.argv[1:])
