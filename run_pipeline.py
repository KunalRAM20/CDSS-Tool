"""
Run the complete SeizeIT2 pipeline end-to-end.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scripts.demo import main

if __name__ == "__main__":
    main()
