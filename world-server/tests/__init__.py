import sys
from pathlib import Path

_SERVER = Path(__file__).resolve().parents[1]
_ROOT = _SERVER.parent
for _p in (str(_SERVER), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
