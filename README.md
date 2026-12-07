# TwinMet — Phát hiện ổ di căn não nhỏ trên MRI T1 sau tiêm bằng học so sánh ngữ cảnh 3D

Đồ án CS406 – Xử lý ảnh và Ứng dụng. Mã nguồn cho phiên bản **1 tháng / GPU miễn phí (Kaggle, Colab)** của proposal
`Proposal_T1post_3D_Research_Gap.md`.

> Chỉ phục vụ nghiên cứu, không dùng cho chẩn đoán lâm sàng.

## 1. Bài toán

| | |
|---|---|
| **Input** | Một volume MRI T1 sau tiêm (NIfTI), kèm spacing và affine |
| **Processing** | nnU-Net v2 3D (tầng ứng viên, ngưỡng thấp) → ứng viên 3D → bộ chấm 2 nhánh (lõi 16 mm + ngữ cảnh 48 mm) học từ cặp ứng viên ghép theo ngoại hình |
| **Output** | Danh sách ổ nghi ngờ: tọa độ (mm), điểm tin cậy, mask 3D |
| **Evaluation** | Độ nhạy theo ổ < 100 mm³ tại 1 FP/scan (FROC), Dice theo ổ, bootstrap theo bệnh nhân |

## 2. Phạm vi 1 tháng so với proposal 12 tuần

| Proposal | Phiên bản này |
|---|---|
| 3 fold OOF trên fit | **2 fold** theo bệnh nhân (2×T4 trên Kaggle train song song); val/test dự đoán bằng ensemble 2 fold |
| nnU-Net 1000 epoch | `nnUNetTrainer_Short`: 120 epoch × 250 iter (đo thời gian/epoch trước rồi chỉnh `detector.epochs`) |
| Thiết kế 2×2 A–D | **Giữ nguyên** (lõi so với lõi+ngữ cảnh, hard negative so với ghép theo ngoại hình) |
| Baseline Girish-filter | **Giữ** (gradient boosting trên đặc trưng độ tin cậy, cường độ, hình dạng, Cᵣ) |
| Ngoại kiểm BEAMSTER | **Giữ**, ngưỡng khóa từ validation |
| Nhánh tinh chỉnh mask | Bỏ: mask lấy từ detector, bộ chấm chỉ chấm lại điểm ứng viên |
| TLC-nnUNet, Mamba/Transformer, đa chuỗi, vành theo mô, đọc mù bởi chuyên gia | Bỏ (ghi vào hướng phát triển) |

## 3. Cấu trúc mã

```
configs/default.yaml           mọi tham số (đường dẫn tự nhận Kaggle/Colab/local)
src/twinmet/
  env.py, config.py            nhận runtime, đường dẫn, override --set key=value
  io.py, lesions.py            đọc NIfTI (z,y,x), brain mask, thành phần liên thông 26 láng giềng
  data/inventory.py            kiểm kê: scans.csv, lesions.csv (thể tích mm³, số lát, nhãn)
  data/split.py                split theo bệnh nhân, phân tầng gánh nặng u + có ổ nhỏ, 2 fold OOF
  detector/nnunet.py           export Dataset501, splits_final.json theo bệnh nhân, lệnh train/predict
  detector/nnUNetTrainer_Short.py   trainer rút gọn, checkpoint mỗi 5 epoch để resume qua phiên 12 h
  candidates.py                xác suất → ứng viên (ngưỡng thấp, tách đỉnh bằng watershed) → nhãn pos/neg/ambiguous
  features.py                  Cᵣ = [mean(lõi) − median(vành)] / (1.4826·MAD(vành)), đặc trưng hình dạng
  cache.py                     cache từng scan: ảnh chuẩn hóa + mask ứng viên (float16, trong bbox não)
  pairs.py                     ghép âm theo (log thể tích, C₃) trong cùng scan; hard negative theo điểm detector
  scorer/                      crop 2 mức, CNN 2 nhánh, loss BCE + λ·softplus(s⁻ − s⁺), 4 ô A–D
  baselines.py                 Girish-style filter; bộ phân loại chỉ nhìn ngoại hình để kiểm tra cân bằng cặp
  eval/matching.py, froc.py    ghép ổ Hungarian (IoU ≥ 0.1), FROC, sens@FP không ngoại suy, Dice, bootstrap
  pipeline.py                  các stage riêng lẻ (inventory, split, nnU-Net, cache, pairs, scorer, eval)
  experiment.py                điều phối: status(), run() bỏ qua bước đã xong, dừng trước hạn 12 h; profile_detector()
  cli.py                       `twinmet <stage>`, gồm `status`, `profile`, `run`
  notebook.py                  khôi phục output phiên Kaggle trước, thông tin GPU
  demo.py                      Analyzer (1 volume → kết quả) + giao diện Gradio
notebooks/twinmet_experiments.ipynb   notebook duy nhất: setup → smoke/profile/run → kết quả → demo
splits/ucsf_split.csv          split đã khóa (chỉ ID, không có dữ liệu ảnh)
scripts/fetch_kaggle_output.ps1 / .sh   tải output Kaggle về twinmet_work/ và cập nhật reports/kaggle/ (mục 9)
reports/kaggle/                bảng kết quả tổng hợp của lần chạy Kaggle gần nhất (được commit)
tests/                         test evaluator + smoke test end-to-end trên dữ liệu giả lập
```

## 4. Cài đặt

```bash
git clone <REPO_URL> twinmet && cd twinmet
pip install -e ".[detector,demo,dev]"
pytest -q            # ~15-20 phút trên CPU, không cần dữ liệu thật
```

## 5. Dữ liệu

* **UCSF-BMSR** (Rudie et al., 2024, doi:10.1148/ryai.230126): giấy phép không cho chia sẻ công khai.
  Kaggle: *Datasets → New dataset → upload thư mục UCSF-BMSR → visibility **Private***; đặt tên có chữ `ucsf` hoặc
  notebook dùng cố định `/kaggle/input/datasets/lngphthao/ucsf-bmsr-v13` (biến `UCSF_ROOT` ở ô setup).
* **BEAMSTER** (figshare doi:10.6084/m9.figshare.29365844): ngoại kiểm, chỉ dùng sau khi khóa mô hình và ngưỡng.
* Mẫu tên file được khai báo trong `configs/default.yaml → data.*` và cần kiểm tra bằng bước inventory.

## 6. Chạy thí nghiệm: một notebook `notebooks/twinmet_experiments.ipynb`

Kaggle: GPU T4×2, Internet ON, attach UCSF (Private) (+BEAMSTER), chạy bằng *Save Version → Save & Run All*.
Từ phiên thứ 2, attach thêm **output của version trước** của chính notebook này: ô setup chép lại `twinmet_work`
và `run()` tiếp tục từ chỗ dừng. BEAMSTER tải từ Hugging Face trong ô setup (`BEAMSTER_HF_REPO`).

1. `MODE = "smoke"` một lần trên môi trường mới (CPU, ~15–20 phút).
2. `MODE = "profile"` (~1 h): 3 epoch nnU-Net mỗi fold, 2 fold song song với `n_proc_DA` ∈ {1, 2, 3} và 1 fold
   chạy một mình → giây/epoch, % GPU, kiểm tra nghẽn CPU (Kaggle T4×2 chỉ có 4 vCPU), ghi `logs/profile_detector.csv`
   và gợi ý `N_PROC_DA`; chỉnh `detector.epochs` cho vừa ngân sách GPU.
3. `MODE = "run"` và chạy lại notebook cho tới khi `experiment.status()` báo mọi bước `done`.

Các bước của `run()` (mỗi bước bỏ qua nếu đã xong). Detector tự lưu checkpoint và dừng ~15 phút trước hạn phiên;
chỉ chừa 1 h khi fold sẽ train xong trong phiên đó (để chạy OOF validation), ước lượng từ giây/epoch.
`run()` ghi % dùng GPU/CPU mỗi 30 s vào `logs/gpu_util.csv`; xem tổng hợp theo bước bằng `experiment.gpu_report(cfg)`.

| Bước | Việc | Tài nguyên |
|---|---|---|
| `inventory`, `split` | kiểm kê, nạp split đã khóa `splits/ucsf_split.csv` | CPU |
| `detector` | preprocess + train fold 0/1 song song (1 fold/GPU), OOF validation | 2×T4, nhiều phiên |
| `candidates` | ensemble predict val/test(/BEAMSTER) chia đôi cho 2 GPU (`-num_parts`); cache ứng viên trên CPU chạy chồng với predict nguồn kế tiếp | 2×T4 + CPU |
| `pairs` | ghép âm theo ngoại hình, hard negative, bảng cân bằng SMD | CPU |
| `pilot` | ô D với λ ∈ {0, 0.25, 1}, khóa λ theo validation → `runs/scorer/chosen_lambda.json` | 1 GPU |
| `cells` | 4 ô A–D tại λ đã chọn | 1 GPU |
| `seeds` | (tùy chọn, `EXTRA_SEEDS=True`) thêm 2 seed cho C, D | 1 GPU |
| `score`, `evaluate` | chấm điểm, FROC, bootstrap, tương tác, pair accuracy | CPU/GPU |

Lệnh tương đương:

```bash
twinmet status
twinmet profile
twinmet run --hours 11.3                    # --steps inventory split ; --extra-seeds
```

Các stage riêng lẻ (`twinmet inventory`, `nnunet-train`, `scorers`, `evaluate`, ...) vẫn dùng được để gỡ lỗi.
Ghi đè tham số: `--set scorer.epochs=20 detector.epochs=2`.

### Danh sách thí nghiệm

| ID | Thí nghiệm | Đọc ở đâu |
|---|---|---|
| E0 | Detector nnU-Net đơn lẻ (baseline) | `summary.csv` dòng `detector` |
| E1 | Bộ lọc kiểu Girish (HistGradientBoosting) | dòng `girish_filter` |
| E2 | Thiết kế 2×2 A–D, tương tác (D−C)−(B−A) | `paired_differences.csv` |
| E3 | Pilot λ (validation) | `chosen_lambda.json` |
| E4 | Cơ chế: pair accuracy, bộ phân loại chỉ ngoại hình, SMD | `pair_accuracy.csv`, `pairs/balance_*.csv` |
| E5 | Độ ổn định: thêm seed cho C, D | phương pháp `C_lam<λ>_s1`, `_s2`, ... |
| E6 | Tiêu chí khớp khác (IoU 0.25, center-in-mask), phân tầng kích thước / tiền sử phẫu thuật, ca lỗi | notebook mục 4 |
| E7 | Ngoại kiểm BEAMSTER (nếu có dữ liệu) | `results/beamster/` |

## 7. Chống rò rỉ dữ liệu

* Split theo **bệnh nhân**; mọi lần chụp của một người ở cùng split và cùng fold (có `assert`).
* `split.csv` bị khóa: chạy lại với kết quả khác sẽ báo lỗi.
* Bộ chấm học trên ứng viên **ngoài fold** (detector chưa thấy ca đó); chọn λ, checkpoint, ngưỡng chỉ trên validation.
* Crop/augment thực hiện sau khi chia, từ cache của từng scan.

## 8. Kết quả đầu ra (`twinmet_work/results/<split>/`)

`summary.csv` (sens ổ nhỏ @0.5/1/2 FP, CI 95 %, điểm vận hành khóa từ val, Dice), `paired_differences.csv`
(D−C, D−B, tương tác (D−C)−(B−A), mỗi phương pháp − detector), `lesions.csv` (từng ổ: phát hiện, Dice),
`pair_accuracy.csv`, `froc.pkl`.

## 9. Lấy kết quả từ Kaggle về máy và chia sẻ cho nhóm

Output của notebook trên Kaggle gồm cả BEAMSTER, bản copy repo (`twinmet_repo/`) và `twinmet_work/`.
Script `scripts/fetch_kaggle_output.*` **chỉ tải `twinmet_work/`** (bỏ luôn `cache/` và `nnUNet_results/` vì rất nặng),
chép vào `twinmet_work/` của repo, rồi chép các bảng kết quả nhỏ sang `reports/kaggle/` để commit.

**Chuẩn bị (một lần):**

1. `pip install -U kaggle` (cần bản mới để có `--file-pattern`; bản cũ vẫn chạy được nhưng sẽ tải toàn bộ rồi xóa phần thừa).
2. Kaggle → *Settings → API → Create New Token* → đặt `kaggle.json` vào `%USERPROFILE%\.kaggle\` (Windows)
   hoặc `~/.kaggle/` (macOS/Linux). Thành viên khác cần được owner **share notebook** (quyền xem) mới tải được.
3. Tên notebook mặc định trong script là `lngphthao/twinmet-experiments` (lấy từ URL `kaggle.com/code/<owner>/<slug>`).
   Nếu khác, sửa biến `Kernel`/`KERNEL` ở đầu script hoặc đặt biến môi trường `TWINMET_KERNEL`.

**Mỗi lần notebook chạy xong** (mở terminal ở thư mục gốc repo):

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy Bypass -File scripts\fetch_kaggle_output.ps1
```

```bash
# macOS / Linux / Git Bash
bash scripts/fetch_kaggle_output.sh
```

Tùy chọn: `-Version 12` / `-v 12` để lấy một version cụ thể; `-Full` / `--full` để tải cả `cache/` và
`nnUNet_results/` (chỉ cần khi chạy demo hoặc suy luận trên máy).

Sau đó commit kết quả để cả nhóm theo dõi:

```bash
git add reports/kaggle
git commit -m "results: kaggle run <ngày>"
git push
```

**Những gì được commit và không được commit:**

| Thư mục | Commit? | Lý do |
|---|---|---|
| `reports/kaggle/` (`summary.csv`, `paired_differences.csv`, `pair_accuracy.csv`, `chosen_lambda.json`, `info.json`, `balance_*.csv`, `split_report.csv`, `config_used.yaml`, `SOURCE.txt`) | **Có** | Chỉ số tổng hợp, nhỏ; lịch sử git cho thấy kết quả thay đổi qua từng lần chạy |
| `twinmet_work/` | **Không** (đã có trong `.gitignore`) | Chứa dữ liệu suy ra từ UCSF-BMSR (cache ảnh, tọa độ và thể tích từng ổ, dự đoán), giấy phép không cho chia sẻ; checkpoint `.pt`/`.pth` vượt giới hạn 100 MB/file của GitHub |

Muốn tiếp tục chạy trên Kaggle thì **không cần** tải về máy: attach output của version trước vào notebook,
ô setup sẽ tự khôi phục `twinmet_work` (mục 6).

## Tài liệu tham khảo chính

Rudie et al. 2024 (UCSF-BMSR) · Isensee et al. 2021 (nnU-Net) · Yoo et al. 2025 · Truong et al. 2026 ·
Girish et al., BraTS-METS 2026 · BEAMSTER 2026 — xem proposal và slide.
