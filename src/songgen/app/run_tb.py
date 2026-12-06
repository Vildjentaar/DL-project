"""Launch TensorBoard with tensorflow disabled so Windows non-ASCII paths (like 'stätrock') don't crash."""

import sys
from pathlib import Path

# Block tensorflow so TensorBoard uses pure-python file I/O
sys.modules["tensorflow"] = None

from tensorboard import default
from tensorboard.program import TensorBoard

tb = TensorBoard(default.get_plugins())
tb.configure(argv=[
    "",
    "--logdir", str(Path("data/runs").resolve()),
    "--port", "6006",
    "--bind_all"
])
sys.exit(tb.main())
