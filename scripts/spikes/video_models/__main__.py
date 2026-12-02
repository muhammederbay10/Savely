"""Entry point for `python -m scripts.spikes.video_models`."""

import sys

from scripts.spikes.video_models.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
