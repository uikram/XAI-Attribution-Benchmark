# Notebooks

`explainable_ai_analysis_original.ipynb` is the project's original single-notebook
implementation, kept unchanged for provenance. It is **not** the supported entry
point and its outputs are from an earlier run whose evaluation protocol differed
from the current one (it validated on the official test split, which the package
no longer does — see "Known differences from the original notebook" in the main
README).

Use the `xai` command line interface or the web app for anything you intend to
report. Everything the notebook did is available there:

| Notebook section | Equivalent command |
|---|---|
| Dataset preparation | `xai prepare-data` |
| Model definitions and training | `xai train` |
| Metrics and confusion matrices | `xai evaluate` |
| Grad-CAM / LIME / RISE figures | `xai compare` |
| Activation maximisation | `xai activation-max` |
