# RepresentativeSelection v2.1 — 七類合併輸出與三篩對接

本版是 v2 的**向後相容更新**。七種選樣策略、逐 Class PCA、Stage 1/2、K Checkpoints、Feature Cache、H100 Chunked Coverage 都保留；新增同一個 `(profile / mode, seed, K)` 的**完整多類別 MVTec 訓練根目錄**。這支選樣程式**不會呼叫或修改 SubspaceAD_**。

## 1. 先修改 Config

請在 `configs/paths.yaml` 指定你自己的 `candidate_root`、`initial_train_root`、獨立 `reference_good_root`、`validation_good_root` 與模型權重路徑；`assume_candidates_verified_good` 只有在候選池皆已確認正常時才能設 `true`，否則請提供 `label_manifest`。

`configs/experiments.yaml` 預設七種 Mode、Seed 42，並新增：

```yaml
combined_training_sets:
  enabled: true
  method: symlink  # symlink | hardlink | copy
```

`symlink` 不會再次複製所有影像，對大型資料集較節省空間，但連結是**絕對路徑**，請勿在分析完成前移動、刪除原始 `selection_runs/` 或候選影像。若要搬到另一台機器，使用 `method: copy` 重新建立，或使用 `hardlink`（僅限相同檔案系統）。

## 2. 執行全部 7 Class

```bash
cd /workspace/Venessa/RepresentativeSelection_v2_1
python scripts/smoke_test.py
python scripts/run_experiments.py --dry-run
python scripts/run_experiments.py
```

`--classes` 不指定時，依 `candidate_root` 的**第一層子資料夾**自動掃描全部 Class。指定 `--classes class1` 則只選 class1，合併結果也只會包含這一類，不能當成七類正式結果。

預設實驗檔含 7 種策略，最大新增 `K=8`，Checkpoints 是 `0、2、4、6、8`。**K 是每類新增張數**，不是七類總新增數；Gate 若未達成指定 K，會標記 incomplete，不能用不足 K 的內容假裝達成。

## 3. 輸出資料結構

```text
outputs/v2_core_comparison/
├── experiment_spec.json
├── checkpoint_manifest.csv       # 原來的逐 Class K 快照
├── downstream_jobs.csv           # 原來的逐 Class 三篩合約
├── combined_manifest.csv         # v2.1 NEW：所有 Mode/Seed/K 合併狀態
├── combined_jobs.csv             # v2.1 NEW：完整七類三篩批次合約
├── combined_training_sets/
│   └── coverage_gate_seed42_<hash>/
│       ├── K000/
│       │   ├── class1/train/good/
│       │   └── ... class7/train/good/
│       ├── K002/
│       ├── K004/
│       ├── K006/
│       └── K008/
├── selection_runs/               # 原來的單類選樣紀錄與快照
├── selection_diagnostics.csv
├── pca_evaluation.csv
└── reports/                      # 原來的各 Class 曲線
```

`combined_jobs.csv` 各列為一個 `mode × seed × K`，包含 `job_id`、`training_root`、`classes`、`status`、`missing_classes`、`baseline_reuse_of`、`results_csv`。只需用 `training_root` 執行一次 `SubspaceAD_`，它會掃描全部類別，逐類建立 PCA。

- `K008`：**每個 Class** 新增八張，七類總計最多新增 56 張。
- `incomplete`：至少有一個類別未達指定 K，不建立該 K 的七類訓練集，也不列入完整 K 比較。
- `reuse_baseline`：相同 Seed 且七類原始訓練影像內容相同時共用 K=0 結果。
- 合併快照會核對來源**內容 SHA256 指紋**，避免影像更動後沿用舊合併結果。

## 4. 已經跑完 v2 的選樣，不想重跑？

新版新增了獨立匯出器。只要既有 v2 實驗目錄仍保留 `checkpoint_manifest.csv`、`experiment_spec.json`、`selection_runs/`：

```bash
python scripts/combine_snapshots.py \
  --experiment-root ./outputs/v2_core_comparison --dry-run
python scripts/combine_snapshots.py \
  --experiment-root ./outputs/v2_core_comparison
```

**不會**重新抽取 DINO 或重新選樣。選樣途中原本未達成的 K 仍會標記 incomplete。

若合併結果已存在但來源資料已變更，會停止並提醒；不要隨意 `--force` 後沿用舊的三篩評估結果。

## 5. 批次三篩（另一包 RS_SubspaceAD_Batch_v2）

先將另一包工具解壓縮到 `/workspace/Venessa/RS_SubspaceAD_Batch_v2`，修改 `subspacead_multiclass_config.json`。先確認三篩的 `val_root`、`test_root`、A1 權重、`rotate`，以及 `subspacead_seed`。本工具和三篩專案維持獨立：它用 subprocess 啟動原本 `SubspaceAD_/main.py`，**不 Import、不修改其原始碼**。

```bash
cd /workspace/Venessa/RS_SubspaceAD_Batch_v2

# 預覽：不啟動三篩
python batch_multiclass.py plan \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2_1/outputs/v2_core_comparison \
  --k 8

# 先跑一份七類快照，確認 Server 的實際 CLI 與輸出
python batch_multiclass.py run \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2_1/outputs/v2_core_comparison \
  --config subspacead_multiclass_config.json --k 8 --limit 1 --execute

# 跑所有可用 K（共用的 K0 只跑一次），已完成工作會跳過
python batch_multiclass.py run \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2_1/outputs/v2_core_comparison \
  --config subspacead_multiclass_config.json --k all --execute

# 匯入每份多類 category_results.csv，產生 Macro/Micro/K 曲線
python batch_multiclass.py analyze \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2_1/outputs/v2_core_comparison \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2_1
```

若只想先看七組最後選樣結果，可以將 `--k 8` 改成 `--k final`；但 **final** 是各模式的最高可達 K，可能不同，不能誤認已控制相同 K。

## 6. 會得到哪些報表？

`outputs/v2_core_comparison/multiclass_reports/`：

- `macro_micro_results.csv`：每個模式/Seed/K 的 Macro Recall、Macro FPR、Macro AUROC、Micro Recall、Micro FPR 等。
- `per_class_results.csv`：7 Class 的 TP/TN/FP/FN、Recall、FPR、Image AUROC。
- `K_vs_macro_recall.png`、`K_vs_macro_fpr.png`、`K_vs_macro_auroc.png`。
- `K_vs_micro_recall.png`、`K_vs_micro_fpr.png`、`K_vs_mean_pca_dim.png`。
- `Class_by_method_recall_delta_K008.png`（若 K=8 有完整配對資料）。
- `multiclass_overview.pdf`（圖表彙編）。

`analyze` 預設也會把多類 `category_results.csv` 回填到原 v2 `downstream_jobs.csv`，並沿用原版分析器產生逐 Class 的 K 曲線（執行前會保留 `downstream_jobs.csv.before_multiclass.bak`）。

`montage` 可額外查看各策略在不同 Class 選了什麼影像：

```bash
python batch_multiclass.py montage \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2_1/outputs/v2_core_comparison --k 8
```

## 7. 注意事項

1. **K=8 是每個 Class 的 K=8**。七類未全數達成時嚴格標記 incomplete。
2. 要比較 Test FPR 和 Image AUROC，Test Set 必須有獨立的正常與異常影像；若只有 NG，不能用不存在的正常樣本估算 FPR。
3. 三篩的 `category_results.csv` 必須包含全部預期 Class。批次工具會嚴格檢查，避免誤收部分結果。
4. v2 的單類模式、`main.py --classes class1` 和原本的 `batch_subspacead.py` 仍保留。
5. **H100/真實 Checkpoint 尚未在交付環境實測**：已跑 CPU 與模擬三篩端到端測試；進公司應先 `--dry-run`、`--limit 1`，再跑全部七類。

**避免混用實驗：** 若先跑單類測試，請使用另外的 `experiment_name`。更新後的 `run_experiments.py` 會拒絕在同一個實驗根目錄混合不同 Class 集合。
