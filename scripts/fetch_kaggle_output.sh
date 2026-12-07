#!/usr/bin/env bash
# Tải output của notebook TwinMet trên Kaggle về twinmet_work/ (CHỈ twinmet_work, không tải BEAMSTER
# và bản copy repo), rồi cập nhật reports/kaggle/ (các bảng kết quả nhỏ, được commit lên GitHub).
#
#   bash scripts/fetch_kaggle_output.sh              # version mới nhất
#   bash scripts/fetch_kaggle_output.sh -v 12        # version cụ thể
#   bash scripts/fetch_kaggle_output.sh --full       # kèm cache/ và nnUNet_results/
#   TWINMET_KERNEL=owner/slug bash scripts/fetch_kaggle_output.sh
set -euo pipefail

# owner/slug của notebook trên Kaggle (xem trên URL: kaggle.com/code/<owner>/<slug>)
KERNEL="${TWINMET_KERNEL:-lngphthao/twinmet-experiments}"
VERSION=""; FULL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -v|--version) VERSION="$2"; shift 2 ;;
    --full) FULL=1; shift ;;
    -k|--kernel) KERNEL="$2"; shift 2 ;;
    *) echo "Tham số không hợp lệ: $1" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$REPO/twinmet_work"
REPORTS="$REPO/reports/kaggle"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

# Các file nhỏ, chỉ số tổng hợp -> được commit (không có dữ liệu ảnh, không có thông tin từng ổ).
SNAPSHOT_FILES=(
  config_used.yaml
  manifests/split_report.csv
  logs/profile_detector.csv
  "pairs/balance_*.csv"
  runs/scorer/chosen_lambda.json
  "runs/scorer/*/info.json"
  "results/*/summary.csv"
  "results/*/paired_differences.csv"
  "results/*/pair_accuracy.csv"
)

command -v kaggle >/dev/null || { echo "Chưa có Kaggle CLI: pip install -U kaggle" >&2; exit 1; }
REF="$KERNEL${VERSION:+/$VERSION}"
if [[ $FULL == 1 ]]; then PATTERN='^twinmet_work/'; else PATTERN='^twinmet_work/(?!cache/|nnUNet_results/)'; fi

echo "==> Tải output của $REF (chỉ twinmet_work$([[ $FULL == 1 ]] || echo ', bỏ cache/ và nnUNet_results/'))"
SRC="$TMP/twinmet_work"
if ! kaggle kernels output "$REF" -p "$TMP" --file-pattern "$PATTERN" || [[ ! -d "$SRC" ]]; then
  echo "!! Không lọc được bằng --file-pattern (Kaggle CLI cũ?) -> tải toàn bộ rồi bỏ phần thừa." >&2
  kaggle kernels output "$REF" -p "$TMP"
  [[ -d "$SRC" ]] || { echo "Output không có twinmet_work. Notebook đã chạy xong chưa? Kiểm tra: kaggle kernels files $REF" >&2; exit 1; }
  [[ $FULL == 1 ]] || rm -rf "$SRC/cache" "$SRC/nnUNet_results"
fi

echo "==> Chép vào $WORK"
mkdir -p "$WORK"
cp -a "$SRC/." "$WORK/"
LOG="$(find "$TMP" -maxdepth 1 -name '*.log' | head -n1)"
[[ -n "$LOG" ]] && { mkdir -p "$WORK/logs"; cp "$LOG" "$WORK/logs/kaggle_run.log"; }

echo "==> Cập nhật $REPORTS"
rm -rf "$REPORTS"; mkdir -p "$REPORTS"
n=0
shopt -s nullglob
cd "$WORK"
for g in "${SNAPSHOT_FILES[@]}"; do
  for f in $g; do
    [[ -f "$f" ]] || continue
    mkdir -p "$REPORTS/$(dirname "$f")"; cp "$f" "$REPORTS/$f"; n=$((n+1))
  done
done
printf 'kernel:  %s\nfetched: %s\nby:      %s\n' "$REF" "$(date '+%Y-%m-%d %H:%M')" "${USER:-?}" > "$REPORTS/SOURCE.txt"
echo "    $n file kết quả."

cat <<MSG

Xong. Để chia sẻ kết quả với nhóm:
  git add reports/kaggle
  git commit -m "results: kaggle run $(date +%F)"
  git push
MSG
