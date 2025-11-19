# Mispronunciation Project

This repository contains code and data for training and running a mispronunciation detection app.

**Quick summary**
- Main app: `4_app.py` (run with Streamlit)
- Training: `2_train_model.py`
- Data processing: `1_prepare_data.py`
- Evaluation: `3_evaluate_model.py`
- Project folders: `data/`, `models/`, `output/`

**Python requirement**
- Use Python 3.11 (recommended). TensorFlow 2.15 wheels are provided for CPython 3.11 on Windows.

**Setup (Windows / PowerShell)**
1. Install Python 3.11 if you don't have it. Example using `winget` (admin not required for per-user install):

```powershell
winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
```

2. Create and activate a project virtual environment (recommended name used in this repo: `.venv311`):

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
```

3. Install project dependencies:

```powershell
pip install -r requirements.txt
```

4. Run the Streamlit app:

```powershell
streamlit run 4_app.py
```

To deactivate the venv:

```powershell
deactivate
```

If you don't have `py` or prefer system `python`, replace `py -3.11` with the full path to your Python 3.11 executable.

**Notes**
- The repo uses `tensorflow==2.15.0` (which pulls `tensorflow-intel` on Windows). This requires Python 3.11 on Windows; installing with Python 3.14 caused a "No matching distribution" error.
- If you need GPU support, install the appropriate `tensorflow` package for GPU and ensure correct NVIDIA drivers/CUDA/cuDNN versions. On Windows, TensorFlow often uses the `tensorflow`/`tensorflow-gpu` packages depending on the release — check TensorFlow docs for exact GPU instructions.

**Project layout**
- `1_prepare_data.py`: data extraction/preprocessing
- `2_train_model.py`: model training
- `3_evaluate_model.py`: evaluation scripts
- `4_app.py`: Streamlit web app to demo/predict
- `data/`: raw and processed datasets (not tracked, large files are ignored by `.gitignore`)
- `models/`: model checkpoints and artifacts (ignored by `.gitignore`)
- `output/`: generated reports, plots, and exported results (ignored by `.gitignore`)

**Git / .gitignore**
- A `.gitignore` has been added/updated to exclude virtual environments, large data files, model artifacts, IDE configs, caches and secrets (`.env`). If you want to track small sample data in `data/`, remove or adjust the matching rule.

**Reproducing the environment (summary commands)**

```powershell
# Install python 3.11 (if needed)
winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements

# Create venv, activate, upgrade pip and install deps
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

# Run the app
streamlit run 4_app.py
```

**Common troubleshooting**
- "No matching distribution found for tensorflow": ensure you are using CPython 3.11 (check `python --version`) and that `pip` is up-to-date.
- If installation fails on large wheels, ensure a stable internet connection and enough disk space.

**Want me to?**
- Commit the `.gitignore` and `README.md` changes for you.
- Add a small `requirements-dev.txt` for development tools.
- Add a short CONTRIBUTING or usage guide for training/evaluation.

---

Created by your pair-programmer assistant. If you want different wording or extra sections (examples, sample commands, environment.yml for Conda), tell me which to add.
