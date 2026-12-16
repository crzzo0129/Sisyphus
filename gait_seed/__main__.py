"""Run the local demo from the repository root with python -m gait_seed."""
from pathlib import Path
import runpy,sys

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    sys.path.insert(0,str(root))
    try:
        runpy.run_path(str(root/'demo.py'),run_name='__main__')
    finally:
        sys.path.pop(0)
