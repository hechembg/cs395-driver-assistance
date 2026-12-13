"""Generate (and optionally execute) the four project notebooks.

The notebooks are thin: they import from src/ and display the tables/figures
the pipeline wrote, so the code lives in one place.

  python notebooks/build_notebooks.py            # write .ipynb files
  python notebooks/build_notebooks.py --execute  # write + run them (needs results/)
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
# venv kernel: python -m ipykernel install --sys-prefix --name cs395
KERNEL = os.environ.get("CS395_KERNEL", "cs395")
SETUP = """import sys, os
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
import pandas as pd
from IPython.display import Image, Markdown, display
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 200)
def fig(name, width=900): display(Image(filename=f'results/figures/{name}', width=width))
def md(name): display(Markdown(Path(f'results/tables/{name}').read_text(encoding='utf-8')))"""

NB = {
    "01_eda.ipynb": [
        ("md", "# 01 – Exploratory data analysis\n\nMerged 13-class dataset of 64×64 road-object crops "
               "(GTSRB signs, Udacity Autti road users and traffic lights, background patches from Udacity and "
               "GTSDB). Built by `python -m src.data`; figures by `python -m src.eda`."),
        ("code", SETUP),
        ("md", "## Dataset composition and class balance"),
        ("code", "pd.read_csv('results/tables/dataset_summary.csv', index_col=0)"),
        ("code", "fig('eda_class_balance.png')"),
        ("md", "## What the crops look like"),
        ("code", "fig('eda_sample_grid.png', 700)"),
        ("code", "fig('eda_mean_images.png')"),
        ("md", "## Object size and brightness\nRoad users and traffic lights are often tiny in the original "
               "frame, so after resizing to 64×64 they are blurry. That is what makes the task hard."),
        ("code", "fig('eda_size_brightness.png')"),
        ("md", "## Interpretable crop statistics and their correlations"),
        ("code", "fig('eda_feature_correlations.png')"),
        ("md", "## Split groups (leakage control)\nGTSRB: one group = one physical sign track (≈30 frames). "
               "Udacity: one group = a 30 s drive chunk. GTSDB: one group = one image."),
        ("code", "pd.read_csv('results/tables/eda_groups.csv', index_col=0)"),
    ],
    "02_features.ipynb": [
        ("md", "# 02 – Feature representations\n\n(a) handcrafted: HOG (1,764-d) + HSV colour histograms "
               "and statistics (56-d); (b) frozen ImageNet ResNet18 embeddings (512-d). Built by "
               "`python -m src.features`; figures by `python -m src.eda --features`."),
        ("code", SETUP),
        ("code", "import json, numpy as np\nfrom src.features import load_blocks\nb = load_blocks()\n"
                 "{k: v.shape for k, v in b.items()}"),
        ("code", "json.loads(Path('results/tables/feature_extraction_ms.json').read_text())"),
        ("code", "fig('features_hog_examples.png')"),
        ("md", "PCA (128 components, fitted inside each training fold) is the shared dimensionality "
               "reduction. The t-SNE plots show that ResNet18 embeddings separate the classes much more "
               "cleanly than HOG+colour."),
        ("code", "fig('features_pca_tsne.png', 1100)"),
    ],
    "03_benchmark.ipynb": [
        ("md", "# 03 – Benchmark\n\nAll models use identical folds: StratifiedGroupKFold(5) × seeds {0, 1}, "
               "so there are 10 paired scores. Hyper-parameters are tuned with RandomizedSearchCV inside each "
               "outer training fold. Run with `python -m src.benchmark`."),
        ("code", SETUP),
        ("code", "md('benchmark_summary.md')"),
        ("code", "fig('bench_macro_f1.png')"),
        ("code", "fig('bench_safety_recall.png')"),
        ("code", "fig('bench_per_class_f1.png', 1100)"),
        ("code", "fig('bench_confusion.png', 1100)"),
        ("code", "fig('bench_calibration.png', 1000)"),
        ("code", "fig('bench_latency_tradeoff.png', 700)"),
        ("md", "## Imbalance handling ablation: class weights vs SMOTE (logistic regression)"),
        ("code", "p = Path('results/tables/imbalance_ablation.md')\nif p.exists(): md('imbalance_ablation.md')"),
    ],
    "04_robustness.ipynb": [
        ("md", "# 04 – Robustness and ablation (contribution track D)\n\nModels are trained on clean "
               "training folds; corruptions are applied to test folds only. Run with "
               "`python -m src.robustness`."),
        ("code", SETUP),
        ("code", "fig('robust_corruption_examples.png', 450)"),
        ("code", "md('robustness_ranking.md')"),
        ("code", "fig('robust_degradation_f1.png', 1200)"),
        ("code", "fig('robust_degradation_pedestrian.png', 1200)"),
        ("md", "## Feature ablation"),
        ("code", "md('ablation_summary.md')"),
        ("code", "fig('robust_feature_ablation.png', 1100)"),
        ("md", "## Real distribution shifts"),
        ("code", "md('shift_summary.md')"),
        ("code", "fig('robust_distribution_shift.png', 1200)"),
        ("md", "## Exploratory (post-hoc): SVM [HOG+colour] + small CNN probability average\n\n"
               "Designed *after* seeing that the two models fail under different corruptions "
               "(SVM: noise, CNN: fog). Equal weights, nothing tuned, but not part of the pre-planned benchmark."),
        ("code", "md('ensemble_clean.md')"),
        ("md", "## Decision layer demo on unseen crops"),
        ("code", "fig('demo_examples.png', 1200)"),
        ("code", "pd.read_csv('results/tables/demo_examples.csv')"),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, HERE / name)
        print("wrote", name)
        if a.execute:
            subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", f"--ExecutePreprocessor.kernel_name={KERNEL}", str(HERE / name)], check=True)


if __name__ == "__main__":
    main()
