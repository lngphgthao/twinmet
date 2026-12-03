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
  pipeline.py, cli.py          các stage, chạy được độc lập qua nhiều phiên
  demo.py                      Analyzer (1 volume → kết quả) + giao diện Gradio
notebooks/                     00 → 04 cho Kaggle/Colab (sinh từ make_notebooks.py), 99 = smoke test
tests/                         test evaluator + smoke test end-to-end trên dữ liệu giả lập
```

## 4. Cài đặt

```bash
git clone <REPO_URL> twinmet && cd twinmet
pip install -e ".[detector,demo,dev]"
pytest -q            # ~1-2 phút trên CPU, không cần dữ liệu thật
```

## 5. Dữ liệu

* **UCSF-BMSR** (Rudie et al., 2024, doi:10.1148/ryai.230126): giấy phép không cho chia sẻ công khai.
  Kaggle: *Datasets → New dataset → upload thư mục UCSF-BMSR → visibility **Private***; đặt tên có chữ `ucsf` hoặc
  `bmsr` để code tự tìm (hoặc set `paths.ucsf_root`). Colab: copy lên Google Drive, `MyDrive/<tên có ucsf>/`.
* **BEAMSTER** (figshare doi:10.6084/m9.figshare.29365844): ngoại kiểm, chỉ dùng sau khi khóa mô hình và ngưỡng.
* Mẫu tên file được khai báo trong `configs/default.yaml → data.*` và cần kiểm tra bằng bước inventory.

## 6. Thứ tự chạy (Kaggle: GPU T4×2, Internet ON; mỗi notebook chạy bằng *Save Version → Save & Run All*)

| Notebook | Việc | Input cần attach | GPU / thời gian ước tính |
|---|---|---|---|
| `00_data_inventory_split` | Kiểm kê, **khóa split** theo bệnh nhân | UCSF (+BEAMSTER) | CPU, < 30 phút |
| `01_detector_nnunet` | Preprocess + train fold 0, 1 song song; tự resume | UCSF + output 00 (+ output lần chạy 01 trước) | 2×T4, 1–2 phiên × ≤ 11 h |
| `02_predict_candidates` | Ensemble predict val/test/BEAMSTER, cache ứng viên, recall tầng ứng viên | UCSF + output 01 | 1 GPU, 1–3 h |
| `03_scorer_2x2` | Ghép cặp, pilot λ, train A–D, chấm điểm, đánh giá | output 02 | 1 GPU, 3–6 h |
| `04_demo_gradio` | Demo upload → kết quả | output 03 | 1 GPU |

Lệnh tương đương:

```bash
twinmet inventory --which ucsf
twinmet split
twinmet nnunet-prepare
twinmet nnunet-train --fold 0 --gpu 0      # và --fold 1 --gpu 1
twinmet nnunet-predict --which val          # test, beamster
twinmet cache --source oof                  # val, test, beamster
twinmet pairs
twinmet scorers --cells D --lambdas 0 0.25 1      # pilot λ trên validation
twinmet scorers --cells A B C D --lambdas 1
twinmet score --source val                  # test, beamster
twinmet evaluate --source test
twinmet pair-accuracy --source test
```

Ghi đè tham số: `--set scorer.epochs=20 detector.epochs=2`.

## 7. Chống rò rỉ dữ liệu

* Split theo **bệnh nhân**; mọi lần chụp của một người ở cùng split và cùng fold (có `assert`).
* `split.csv` bị khóa: chạy lại với kết quả khác sẽ báo lỗi.
* Bộ chấm học trên ứng viên **ngoài fold** (detector chưa thấy ca đó); chọn λ, checkpoint, ngưỡng chỉ trên validation.
* Crop/augment thực hiện sau khi chia, từ cache của từng scan.

## 8. Kết quả đầu ra (`twinmet_work/results/<split>/`)

`summary.csv` (sens ổ nhỏ @0.5/1/2 FP, CI 95 %, điểm vận hành khóa từ val, Dice), `paired_differences.csv`
(D−C, D−B, tương tác (D−C)−(B−A), mỗi phương pháp − detector), `lesions.csv` (từng ổ: phát hiện, Dice),
`pair_accuracy.csv`, `froc.pkl`.

## Tài liệu tham khảo chính

Rudie et al. 2024 (UCSF-BMSR) · Isensee et al. 2021 (nnU-Net) · Yoo et al. 2025 · Truong et al. 2026 ·
Girish et al., BraTS-METS 2026 · BEAMSTER 2026 — xem proposal và slide.
