"""Keep the six assignment 2 commands available at the repository root."""
from pathlib import Path
import sys

if __name__ == "__main__":
    # The same module also runs as a standalone project inside assignment2/.
    sys.path.insert(0, str(Path(__file__).resolve().parent / "assignment2"))
    from assignment2.main import main

    raise SystemExit(main())
