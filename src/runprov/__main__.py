"""Entry point, so `python -m runprov` and the console script are the same thing."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
