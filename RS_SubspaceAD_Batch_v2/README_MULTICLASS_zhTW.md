# RS_SubspaceAD_Batch v2 — 全部 Class 批次三篩

本包有兩套入口：

- `batch_multiclass.py`：**新的主要入口**，消耗 RepresentativeSelection v2.1 的 `combined_jobs.csv`，**每份 Training Root 一次跑全部 Class**，輸出 Macro/Micro 報表。
- `batch_subspacead.py`：原本 v1 入口，使用 `downstream_jobs.csv`，只跑單一 Class，供 Debug 與舊實驗沿用。

兩者都用 subprocess 執行外部 `SubspaceAD_/main.py`，**不 Import 或修改三篩原始碼**。

## 第一步：先產生 Combined Training Roots

在更新後的 RepresentativeSelection v2.1：

```bash
cd /workspace/Venessa/RepresentativeSelection_v2_1
python scripts/run_experiments.py --dry-run
python scripts/run_experiments.py
```

請確認 `outputs/v2_core_comparison/combined_jobs.csv` 已存在，並且指定 K 的所有 Class 都是可執行狀態。

## 第二步：設定批次三篩

修改本包的 `subspacead_multiclass_config.json`：

- `subspacead_dir`：實際 `/workspace/Venessa/SubspaceAD_` 路徑。
- `val_root`、`test_root`：所有模式**共同**的驗證／測試根目錄。
- `subspacead_seed`：**固定三篩 Seed=42**，與 Selection Seed 分開控制。若設 `null`，沿用每組選樣 Seed。
- `static_args`：預設沿用你提供的 A1、672、`rotate`×30、`mtopk` 0.005、FPR constrained 0.01、D1/D2。

`static_args` **不能**自行加入 `--train_root`、`--categories`、`--seed`、`--outdir` 等被工具管理的參數。

## 第三步：執行與分析

```bash
cd /workspace/Venessa/RS_SubspaceAD_Batch_v2
EXP=/workspace/Venessa/RepresentativeSelection_v2_1/outputs/v2_core_comparison

# A. 預覽所有 K 的三篩工作，不真的執行
python batch_multiclass.py plan --experiment-root "$EXP" --k all

# B. 先試一組完整 7 Class（該組只會建立一次 DINO，逐類 PCA）
python batch_multiclass.py run --experiment-root "$EXP" \
  --config subspacead_multiclass_config.json --k 8 --limit 1 --execute

# C. 正式跑所有模式和 K。共用 K=0 baseline 不重複執行
python batch_multiclass.py run --experiment-root "$EXP" \
  --config subspacead_multiclass_config.json --k all --execute --continue-on-error

# D. 產生跨七類 Macro/Micro 與逐類統計
python batch_multiclass.py analyze --experiment-root "$EXP" \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2_1
```

沒有 `--execute` 時，run 只會顯示計畫與第一組完整指令。重新執行時，會略過 `results_csv` 已存在且類別檢查通過的工作。若更改三篩參數，應建立**新的實驗結果目錄**或使用 `--rerun`，不可把不同設定下的結果混在一起。

## 已經有七份完整七類 category_results.csv？

假設在 `/workspace/all_results/random_only/`、`coverage_only/` 等模式目錄，各自只有一份 `category_results.csv`，可以不用重跑三篩：

```bash
python batch_multiclass.py bind --experiment-root "$EXP" \
  --results-root /workspace/all_results --k 8
python batch_multiclass.py bind --experiment-root "$EXP" \
  --results-root /workspace/all_results --k 8 --execute
python batch_multiclass.py analyze --experiment-root "$EXP" \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2_1
```

對多個 K、Seed 或 Profile 名稱不一致的資料，請使用 `--mapping-csv`（欄位 `job_id,results_csv`），不要用資料夾名稱猜測配對。

## 輸出

- `combined_jobs.csv`：每個 Mode/Seed/K 的訓練路徑及正確三篩結果路徑。
- `subspacead_multiclass_results/<job_id>/.../category_results.csv`：七類 + MacroAvg。
- `subspacead_multiclass_logs/`：各次執行命令、Log 和結束碼。
- `multiclass_reports/macro_micro_results.csv`、`per_class_results.csv`。
- `multiclass_reports/K_vs_macro_recall.png`、`K_vs_macro_fpr.png`、`K_vs_macro_auroc.png`、跨類 Heatmap 與 `multiclass_overview.pdf`。
- `analyze` 還可把七類結果回填到舊 v2 逐類報表；原 `downstream_jobs.csv` 有變更時會先建立備份。

## 錯誤保護

- 無完整七類 Training Root 或 `category_results.csv` 少一類：報錯，不產生假的 MacroAvg。
- 某個 Class 選不到指定 K：該 `(Mode,Seed,K)` 標記 incomplete，不執行三篩。
- Macro Recall、FPR 是逐類指標**平均**；Micro Recall、FPR 則由全部 TP/TN/FP/FN 加總後重算。
- 沒有 Test Good，無法可靠計算 FPR／AUROC；指標不應臆測。
- 沒有 H100／AnomalyVFM 權重的環境中已通過**模擬三篩的 CPU 整合測試**；真實 Server 仍需先跑一組確認。
