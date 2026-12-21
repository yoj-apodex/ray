"""Run the image's supervisor worker after a custom launcher sets up its environment."""

import os
import sys

if __name__ == "__main__":
    # The agent supplies an absolute interpreter path followed by the original
    # worker script and its arguments. Keep the process ID and signal handling.
    os.execv(sys.argv[1], sys.argv[1:])
