# Breast Cancer Classification (breast_cancer_ML)

Brief project to preprocess the Wisconsin Breast Cancer dataset, train KNN / Naive Bayes / a simple Neural Network, and evaluate each model.

**Repository structure**
- `main.py` — orchestrates preprocessing, training, and evaluation.
- `Data/` — dataset files (`wdbc.data`, `wdbc.names`).
- `src/` — source modules:
  - `preprocess.py` — loads and preprocesses the data (scaling, SMOTE).
  - `train.py` — training functions for KNN, Naive Bayes, and a TensorFlow NN.
  - `evaluate.py` — evaluation helpers for saved models.
- `models/` — model artifacts (ignored by `.gitignore`).
- `notebook/` — Jupyter notebook exploration.

**Quick start (Windows / PowerShell)**
1. (Optional) Create/activate the project venv. If you already have the included `venv`, activate it:

```powershell
& .\venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Run the project (this will preprocess, train and evaluate):

```powershell
python main.py
```

Models will be saved to the `models/` directory:
- `models/knn_model.pkl`
- `models/nb_model.pkl`
- `models/nn_model.h5`

**Notes**
- Input data is expected at `Data/wdbc.data` (the repo includes `Data/wdbc.names` and expects the `.data` file).
- The neural network uses TensorFlow and saves a `.h5` model.
- The repository's `.gitignore` already ignores `models/`, large files and temporary files.

**Editing / Running guidance**
- If VS Code/Pylance flags `tensorflow` imports, ensure the workspace Python interpreter is set to the environment where `tensorflow` is installed.
- You can run just parts of the pipeline by importing the functions in `src/` from an interactive session or notebook.
