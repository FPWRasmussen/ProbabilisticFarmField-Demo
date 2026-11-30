# Probabilistic farm field: interactive demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FPWRasmussen/ProbabilisticFarmField-Demo/blob/main/explorer_colab.ipynb)

A surrogate of the wind field around offshore wind farms in which every input is a probability distribution. This
demo lets you state the uncertainties of a scene and see the mean hub-height velocity deficit and its spread (sigma)
from one forward pass of the model, with no sampling:

* flow: wind speed (mean, sd, normal or uniform law), ambient turbulence intensity (mean, sd, law), wind direction sd
  about the nominal direction (the wind blows along +x);
* per farm: the layout (exact positions of a listed farm, the scene's own stated density raster, or a uniform raster
  in the outline) with turbine count, minimum spacing and regularity ranges, and the turbine type (exact, a weighted
  set of catalogue types, or a box of rotor diameter, hub height and rated power);
* out: maps of the mean deficit and of sigma, a profile across the wakes with mean ± sigma, per-farm numbers, the
  model's time, and the inputs that lie outside what the model was trained on.

Layouts enter the model as density rasters, the flow as quantile vectors and the turbine types as weighted atoms. The
scenes are the 286 test scenes of the model's synthetic data set (PyWake fields of generated farms); the model is the
pilot checkpoint `pff_unc_dvec_s1`.

## Start on Colab

Open the notebook with the badge above and run its first cell, which is:

```python
import os
if not os.path.exists("/content/demo"):
    !git clone -q --depth 1 https://github.com/FPWRasmussen/ProbabilisticFarmField-Demo /content/demo
%cd /content/demo
!pip install -q -r requirements.txt
import start_demo
start_demo.fetch()                 # the checkpoint and test scenes: release asset data-v1, about 145 MB
server = start_demo.start()        # the app in the background, on the GPU if the runtime has one
start_demo.colab_open()            # a link through Colab's port proxy, and the app in the notebook
```

For the GPU choose Runtime > Change runtime type > T4 GPU first; on the CPU a changed statement takes 10-20 s, a
changed map height or profile position less.

## Start locally

```
git clone https://github.com/FPWRasmussen/ProbabilisticFarmField-Demo && cd ProbabilisticFarmField-Demo
python3 -m pip install -r requirements.txt
python3 start_demo.py              # downloads the data once, serves http://127.0.0.1:8050 and opens the browser
```

## Contents

* `explorer_colab.ipynb`, `start_demo.py`: the notebook and the starter (data download, background server, proxy).
* `WakeModels/`: the app (`ProbabilisticFarmField/app/explorer.py`) and a copy of exactly the modules it imports,
  unchanged, at their paths in the source repositories (ProbabilisticFarmField, WakeField3D, WakeData,
  CorRESWakeSurrogate) and the figure style; `VENDORED.md` lists each file's source repository and commit. The app
  is developed in ProbabilisticFarmField and copied here by its `scripts/sync_demo.sh`.
* Release `data-v1`, asset `pff_demo_data.zip` (not in git: GitHub refuses files over 100 MB): the model checkpoint,
  the test scenes and the reference turbine's C_T table, unpacked into `WakeModels/ProbabilisticFarmField/outputs/`.

## Licence

MIT (see `LICENSE`), for the whole repository including the release assets. The model weights and the test scenes
are research outputs, provided as is, without any warranty of accuracy or fitness for a purpose.
