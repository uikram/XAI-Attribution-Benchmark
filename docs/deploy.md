# Deploying on a server

## Bare metal

```bash
sudo apt-get update && sudo apt-get install -y python3-venv libgomp1 libglib2.0-0

git clone <your-repository-url> /srv/xai && cd /srv/xai
python3 -m venv .venv && source .venv/bin/activate

# CPU-only. Drop the index URL for the CUDA build.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[app]"

export XAI_PROJECT_ROOT=/srv/xai
export MPLBACKEND=Agg

xai info
xai prepare-data
xai evaluate
```

With conda instead of venv:

```bash
conda create -n xai_env python=3.12 -y
conda activate xai_env
pip install torch torchvision
pip install -e ".[app,dev]"
conda env config vars set XAI_PROJECT_ROOT=/srv/xai MPLBACKEND=Agg -n xai_env
conda activate xai_env
```

`conda env config vars` survives reactivation, so the paths do not need to be
exported again in each shell.

## Environment variables

| Variable | When to set it |
|---|---|
| `XAI_PROJECT_ROOT` | Always, unless you run from the project directory. Decides where `data/`, `artifacts/` and `outputs/` live. |
| `MPLBACKEND=Agg` | Always on a headless box, so matplotlib does not look for a display. |
| `OMP_NUM_THREADS` | CPU training only. Leave unset on a GPU machine. |
| `CUDA_VISIBLE_DEVICES` | Shared GPU machines, to pin one card. The project needs under 2 GB. |

`xai info` prints the resolved paths and the device it will use. Check it before
a long run.

## Picking a GPU on a shared machine

`nvidia-smi` lists what is busy. Pin an idle card:

```bash
export CUDA_VISIBLE_DEVICES=0
```

Device selection is `auto` by default and prefers CUDA, then Apple MPS, then
CPU. Asking for an unavailable accelerator is an error rather than a silent fall
back to CPU, so a misconfigured deployment fails loudly.

## Running the app as a service

```ini
# /etc/systemd/system/xai-app.service
[Unit]
Description=XAI image classification app
After=network.target

[Service]
Type=simple
User=xai
WorkingDirectory=/srv/xai
Environment=XAI_PROJECT_ROOT=/srv/xai
Environment=MPLBACKEND=Agg
Environment=CUDA_VISIBLE_DEVICES=0
ExecStart=/srv/xai/.venv/bin/xai app --host 0.0.0.0 --port 7860
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now xai-app
sudo systemctl status xai-app
journalctl -u xai-app -f
```

Gradio has no authentication. If the machine is reachable from the internet,
bind to `127.0.0.1` and tunnel, or put nginx in front with auth.

## Docker

This path is written but has not been built and run, so treat it as untested.

```bash
docker compose build
docker compose run --rm xai prepare-data
docker compose run --rm xai evaluate
docker compose up -d
```

`data/`, `artifacts/` and `outputs/` bind-mount from the host, so the dataset is
downloaded once and weights and figures survive a rebuild. For GPU, swap the
base image and the torch install as the comment at the bottom of the Dockerfile
describes, then run with `--gpus all`.

## Dependency pinning

`pip install -e ".[app,dev]"` resolves everything on its own;
`requirements.txt` is optional.

- `requirements.txt` has version ranges matching `pyproject.toml`. Use this on a
  mirror or proxy that lags behind PyPI.
- `requirements-lock.txt` has the exact versions the project was verified
  against, for bit-identical environments. Needs an index carrying current
  releases.

The code is verified on torch 2.6.0 and 2.9.1. Accuracy, F1, ROC AUC and all
faithfulness scores matched to four or more decimal places across that version
gap and across CPU to GPU.

## Troubleshooting

**`CheckpointError` about the file format.** The checkpoints were written by a
newer torch than the one reading them. Retrain: `xai train`, a few minutes on a
GPU.

**`DataError` naming `prepare-data`.** The CIFAR-10 cache is missing. Run
`xai prepare-data`. The download can be cut off mid-transfer; rerunning resumes
safely.

**SHAP skipped in the app.** SHAP draws its background sample from the training
split, so it needs the dataset on the machine serving the app. The interface
says so rather than failing.

**`xai evaluate` reports no checkpoint.** Commands that need weights check for
them before preparing data, so this fails fast rather than after a 170 MB
download. Run `xai train` or copy `artifacts/` across.
