"""WakeData: generation of the wind-field and scene data of every surrogate model, and tools on it.

`DATA_ROOT` is where every data folder is read and written (``WD_DATA_ROOT`` overrides it): the
shared data location until the data moves into WakeData once the cluster queues are empty,
FarmFieldSurrogate/outputs/data next to this repository (locally and on the cluster).
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("WD_DATA_ROOT", "") or ROOT.parent / "FarmFieldSurrogate" / "outputs" / "data")
