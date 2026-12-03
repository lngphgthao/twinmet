"""Generate the Kaggle/Colab notebooks from one place:  python notebooks/make_notebooks.py
Each notebook starts with the same setup cell (clone/pull repo, install, detect runtime)."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

SETUP = r'''# ==== Setup (identical in every notebook) ====
REPO_URL = "https://github.com/<YOUR_GITHUB_USER>/twinmet.git"   # TODO: set after pushing the repo
BRANCH = "main"
# Extra config overrides, e.g. if the Kaggle dataset folder name does not contain "ucsf"/"bmsr":
CFG_OVERRIDES = [
    # "paths.ucsf_root=/kaggle/input/my-ucsf-upload",
    # "paths.beamster_root=/kaggle/input/beamster",
]

import os, sys, subprocess
IN_KAGGLE = os.path.exists("/kaggle/input")
try:
    import google.colab  # noqa
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

REPO_DIR = "/tmp/twinmet_repo" if IN_KAGGLE else ("/content/twinmet_repo" if IN_COLAB else os.path.abspath(".."))
url = REPO_URL
token = None
try:  # optional: private repo -> store a GitHub token as secret "GITHUB_TOKEN"
    if IN_KAGGLE:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("GITHUB_TOKEN")
    elif IN_COLAB:
        from google.colab import userdata
        token = userdata.get("GITHUB_TOKEN")
except Exception:
    pass
if token:
    url = REPO_URL.replace("https://", f"https://{token}@")
if (IN_KAGGLE or IN_COLAB):
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "-q", "-b", BRANCH, url, REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "-q"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{REPO_DIR}[detector,demo]"], check=True)
sys.path.insert(0, f"{REPO_DIR}/src")

from twinmet.config import load_config
from twinmet import pipeline as pl, notebook as nbh
cfg = load_config(None, CFG_OVERRIDES)
print("runtime:", cfg["paths"]["runtime"], "| GPU:", nbh.gpu_info())
print({k: cfg["paths"][k] for k in ("work_dir", "scratch_dir", "ucsf_root", "beamster_root")})
if IN_KAGGLE:
    nbh.restore_work_dir(cfg)   # continue from previous notebook versions attached as inputs
'''


def nb(title: str, intro: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\n{intro}"), nbf.v4.new_code_cell(SETUP)]
    for kind, src in cells:
        n.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src))
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    n.metadata["accelerator"] = "GPU"
    return n


NOTEBOOKS = {
    "00_data_inventory_split.ipynb": nb(
        "00 · Data inventory and patient-level split",
        "CPU is enough. Kaggle: attach the private UCSF-BMSR dataset (and BEAMSTER if available).\n"
        "Run with **Save Version → Save & Run All** so `twinmet_work/manifests` is kept as output.",
        [
            ("md", "## 1. Inventory\nPrints counts, spacings, label values and lesion volumes. **Check `label values seen`** and "
                   "set `data.ucsf.lesion_labels` in `CFG_OVERRIDES` if needed before splitting."),
            ("code", "scans, les = pl.run_inventory(cfg, 'ucsf', workers=4)\nscans.head()"),
            ("code", "if cfg['paths']['beamster_root']:\n    b_scans, b_les = pl.run_inventory(cfg, 'beamster', workers=4)"),
            ("md", "## 2. Lesion size distribution"),
            ("code", "import numpy as np, matplotlib.pyplot as plt\n"
                     "fig, ax = plt.subplots(figsize=(7,3))\n"
                     "ax.hist(np.log10(les.volume_mm3), bins=60); ax.axvline(2, color='r', ls='--', label='100 mm³')\n"
                     "ax.set_xlabel('log10 lesion volume (mm³)'); ax.legend(); plt.show()"),
            ("md", "## 3. Lock the split (patient level; fit / val / test, 2 OOF folds inside fit)\n"
                   "`split.csv` is refused if it already exists with different content."),
            ("code", "split = pl.run_split(cfg)\nsplit.groupby(['split','fold']).patient_id.nunique()"),
            ("md", "## 4. Look at a few small lesions on three planes"),
            ("code", "from twinmet import io\nfrom twinmet.demo import three_plane\nfrom twinmet.lesions import components\n"
                     "r = scans[scans.n_lesions > 0].iloc[0]\nv = io.read(r.t1post); s = io.read(r.seg)\n"
                     "lab, n = components(io.binarize_labels(s.array, cfg['data']['ucsf']['lesion_labels']))\n"
                     "small = les[(les.scan_id == r.scan_id)].sort_values('volume_mm3').head(3)\n"
                     "for x in small.itertuples():\n"
                     "    plt.figure(figsize=(9,3)); plt.imshow(three_plane(v.array, lab, x.lesion, (x.cz, x.cy, x.cx), v.spacing));\n"
                     "    plt.title(f'{r.scan_id} lesion {x.lesion}: {x.volume_mm3:.1f} mm³'); plt.axis('off'); plt.show()"),
        ]),
    "01_detector_nnunet.ipynb": nb(
        "01 · Stage-1 detector: nnU-Net v2 (T1-post only), 2 patient-level OOF folds",
        "Kaggle **GPU T4 ×2**: fold 0 and fold 1 train in parallel, one per GPU. Colab: one fold per session.\n"
        "Attach the output of notebook 00 (manifests) and, from the 2nd session on, the previous version of this "
        "notebook (checkpoints) as inputs. Training resumes automatically from `checkpoint_latest.pth`.\n\n"
        "Profile first: run with `detector.epochs=2` once to measure seconds/epoch, then set the budget.",
        [
            ("code", "# Preprocessing is redone on the fast scratch disk each session (~20-40 min).\n"
                     "pl.nnunet_prepare(cfg, num_proc=4)"),
            ("code", "import os\nos.environ['nnUNet_n_proc_DA'] = '2'   # 4 CPU cores shared by two trainings\n"
                     "logs = [f\"{cfg['paths']['work_dir']}/logs/nnunet_fold{k}.log\" for k in range(cfg['split']['oof_folds'])]\n"
                     "n_gpu = max(1, nbh.gpu_info().count('\\n') + 1)\n"
                     "FOLDS = list(range(cfg['split']['oof_folds'])) if n_gpu > 1 else [0]   # Colab: change to [1] next session\n"
                     "procs = [nbh.launch(['nnunet-train', '--fold', str(k), '--gpu', str(i % n_gpu), '--set', *CFG_OVERRIDES], logs[k])\n"
                     "         for i, k in enumerate(FOLDS)]\n"
                     "nbh.wait(procs, [logs[k] for k in FOLDS], every=600, max_hours=11.0)"),
            ("code", "from IPython.display import Image, display\nfrom twinmet.detector import nnunet as nn\n"
                     "d = cfg['detector']\nfor k in range(cfg['split']['oof_folds']):\n"
                     "    p = nn.fold_dir(cfg['paths']['work_dir'] + '/nnUNet_results', d['dataset_name'], k, d['trainer']) / 'progress.png'\n"
                     "    if p.exists(): display(Image(str(p)))"),
        ]),
    "02_predict_candidates.ipynb": nb(
        "02 · Ensemble prediction and candidate cache",
        "Needs both fold models finished. Builds candidates for OOF-fit, val, test (and BEAMSTER) and answers the "
        "proposal's early decision: how many small lesions are *found by the candidate stage* but lost at 1 FP/scan?",
        [
            ("code", "for which in ['val', 'test'] + (['beamster'] if cfg['paths']['beamster_root'] else []):\n"
                     "    pl.nnunet_predict(cfg, which)"),
            ("code", "for src in ['oof', 'val', 'test'] + (['beamster'] if cfg['paths']['beamster_root'] else []):\n"
                     "    pl.build_cache(cfg, src, workers=3, delete_npz=(src != 'oof'))"),
            ("md", "## Early decision (proposal §8)\nCandidate-stage recall vs. detector-only sensitivity at 1 FP/scan on **validation**."),
            ("code", "import pandas as pd\nfrom twinmet.eval import froc\n"
                     "vc, vg = pl.load_candidates(cfg, 'val')\nvl = pd.read_csv(f\"{cfg['paths']['work_dir']}/candidates/val_lesions.csv\")\n"
                     "small = vl.volume_mm3 < cfg['data']['small_lesion_mm3']\n"
                     "ft = froc.build_froc(vg, cfg['data']['small_lesion_mm3'])\n"
                     "print('candidate recall small:', vl[small].covered.mean().round(3), '| detector sens small @1FP:', round(ft.sens_at(1.0,'small')[0],3))\n"
                     "print('candidates/scan:', len(vc)/len(vg))"),
        ]),
    "03_scorer_2x2.ipynb": nb(
        "03 · Appearance-matched pairs and the 2×2 candidate scorer (A–D)",
        "Cells: A core+hard-neg · B core+matched · C context+hard-neg · **D context+matched (proposed)**. "
        "Same BCE pool, detector, candidates, backbone and budget in all cells. "
        "Model selection on validation only; test and BEAMSTER are evaluated once at the end.",
        [
            ("code", "pairs = pl.mine_pairs(cfg, 'oof')   # prints balance (SMD) and appearance-only pair accuracy"),
            ("md", "## Pilot: pair-loss weight λ on validation (cell D only)"),
            ("code", "LAMBDAS = [0.0, 0.25, 1.0]\npl.train_scorers(cfg, cells=['D'], lambdas=LAMBDAS)\n"
                     "import json, glob\n[json.load(open(p)) for p in sorted(glob.glob(cfg['paths']['work_dir'] + '/runs/scorer/D_*/info.json'))]"),
            ("code", "LAMBDA = 1.0   # <- set from the pilot (best validation sens_small_1fp), then lock\n"
                     "pl.train_scorers(cfg, cells=['A', 'B', 'C', 'D'], lambdas=[LAMBDA])"),
            ("md", "## Score and evaluate (validation → locked thresholds → test / BEAMSTER)"),
            ("code", "for src in ['val', 'test'] + (['beamster'] if cfg['paths']['beamster_root'] else []):\n    pl.score_split(cfg, src)"),
            ("code", "res_val = pl.evaluate(cfg, 'val')"),
            ("code", "res_test = pl.evaluate(cfg, 'test')\npl.pair_accuracy(cfg, 'test')"),
            ("code", "if cfg['paths']['beamster_root']:\n    res_ext = pl.evaluate(cfg, 'beamster')"),
            ("md", "## FROC figure"),
            ("code", "import pickle, matplotlib.pyplot as plt\n"
                     "tabs = pickle.load(open(cfg['paths']['work_dir'] + '/results/test/froc.pkl', 'rb'))\n"
                     "fig, ax = plt.subplots(figsize=(6,4))\nfor m, ft in tabs.items():\n"
                     "    if m in ('detector', 'girish_filter') or m.endswith(f'_lam{LAMBDA:g}_s2026'):\n"
                     "        f, s = ft.curve('small'); ax.step(f, s, where='post', label=m)\n"
                     "ax.set_xlim(0, 3); ax.axvline(1, color='k', ls=':'); ax.set_xlabel('FP / scan'); ax.set_ylabel('sensitivity (<100 mm³)')\n"
                     "ax.legend(fontsize=8); plt.show()"),
            ("md", "## Failure cases: small lesions rescued / lost by D vs C"),
            ("code", "import pandas as pd\nlt = pd.read_csv(cfg['paths']['work_dir'] + '/results/test/lesions.csv')\n"
                     "D, C = f'D_lam{LAMBDA:g}_s2026', f'C_lam{LAMBDA:g}_s2026'\n"
                     "w = lt[lt.small].pivot_table(index=['scan_id','gt'], columns='method', values='detected').astype(bool)\n"
                     "print('rescued by D:', int((w[D] & ~w[C]).sum()), '| lost by D:', int((~w[D] & w[C]).sum()), '| both missed:', int((~w[D] & ~w[C]).sum()))"),
        ]),
    "04_demo_gradio.ipynb": nb(
        "04 · Demo (Gradio)",
        "Upload a T1-post NIfTI → candidates + scores + 3-plane views + mask. Uses the trained nnU-Net folds and the "
        "best D scorer. **Research illustration only, not for diagnosis.**",
        [
            ("code", "import glob\nfrom twinmet.demo import Analyzer, build_app\nfrom twinmet.detector import nnunet as nn\n"
                     "d = cfg['detector']\nmodel_dir = nn.fold_dir(cfg['paths']['work_dir'] + '/nnUNet_results', d['dataset_name'], 0, d['trainer']).parent\n"
                     "scorer = sorted(glob.glob(cfg['paths']['work_dir'] + '/runs/scorer/D_*/best.pt'))[-1]\n"
                     "an = Analyzer(cfg, model_dir, scorer, folds=range(cfg['split']['oof_folds']))\n"
                     "THRESHOLD = 0.5   # use the threshold locked on validation (results/val/summary.csv)"),
            ("code", "build_app(an, default_threshold=THRESHOLD).launch(share=True, debug=False)"),
        ]),
    "99_smoke_test_synthetic.ipynb": nb(
        "99 · Smoke test on synthetic data (no dataset, CPU ok)",
        "Checks that every stage after nnU-Net runs in this environment before spending GPU hours.",
        [("code", "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pytest'], check=True)\n"
                  "r = subprocess.run([sys.executable, '-m', 'pytest', '-q', f'{REPO_DIR}/tests'], capture_output=True, text=True)\n"
                  "print(r.stdout[-3000:], r.stderr[-2000:])")]),
}

if __name__ == "__main__":
    for name, n in NOTEBOOKS.items():
        nbf.write(n, HERE / name)
        print("wrote", name)
