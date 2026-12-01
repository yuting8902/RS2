# 舊版單類批次工具 + v2 Multi-class 功能

新的多類批次使用說明：[README_MULTICLASS_zhTW.md](README_MULTICLASS_zhTW.md)。原本 `batch_subspacead.py` 單類執行功能仍保留。

# RS v2 × SubspaceAD 批次執行工具（獨立附加腳本）

此工具 **不修改** `RepresentativeSelection_v2` 或 `SubspaceAD_` 原始碼。它透過 `subprocess` 呼叫 `SubspaceAD_/main.py`，並透過 v2 原有的 `downstream_jobs.csv`／`scripts/analyze_results.py` 對應及彙整結果。

工具僅使用 Python 標準函式庫。已在模擬版 SubspaceAD 上測試；**尚未在你的 H100 或真實三篩環境實測**。

## 1. v2 run_experiments.py 預設跑哪些？

執行：

```bash
cd /workspace/Venessa/RepresentativeSelection_v2
python scripts/run_experiments.py --classes class1
```

實際讀取 `configs/experiments.yaml`：

- 實驗名稱：`v2_core_comparison`
- 七種模式：`random_only`, `coverage_only`, `residual_only`, `random_residual`, `coverage_residual`, `random_gate`, `coverage_gate`
- Random seed：`42`
- `configs/selection.yaml` 預設 `max_new_images_per_class: 8`
- `checkpoints.mode: auto`, `target_intervals: 4`，指定 K=0、2、4、6、8
- `stage1.score: mean`, `residual_gate.metric: mean`, `stage2.gate_metric: mean`, `augmentation.enabled: false` 等預設值，若在 YAML 另行覆蓋則依覆蓋後設定

每一個 mode/seed/class **只執行一次選樣到最大 K**，然後輸出 K Snapshot。若七組都達 K8、單一 Class/Seed，三篩評估工作為 7×4+1 = **29 個不同訓練集**（其中 K0 共享）。某些 Gate 若選不到 K8，對應 Snapshot 不會產生，因此實際工作數會較少或有額外的 final_actual 節點。

要做實驗 Grid 時：

```bash
python scripts/run_experiments.py --classes class1 \
  --experiments configs/experiments_residual_metrics.yaml

python scripts/run_experiments.py --classes class1 \
  --experiments configs/experiments_coverage_scores.yaml
```

這兩份範例分別是 **6 種 Residual Metrics 組合**及 **9 種 Coverage Scores 組合**，不是預設七種比較的一部分。

主要輸出：

```text
outputs/v2_core_comparison/
├── selection_runs/               # 每個 profile/seed/class 的決策與 K 訓練集
├── selection_runs.csv            # 每次選樣摘要
├── selection_diagnostics.csv     # 每次提案的 Coverage/Residual/Gate 訊息
├── selection_progress.csv        # 接受數進度及時間
├── checkpoint_manifest.csv       # K Snapshot 實際位置
├── pca_evaluation.csv            # val/good 的 PCA 誤差
├── downstream_jobs.csv           # 給三篩使用的對照清單（重點）
└── reports/                      # 選樣／PCA 診斷圖
```

`downstream_jobs.csv` 一列對應一個下游評估，欄位包含 `job_id, run_id, mode, seed, class_name, k, training_root, baseline_reuse_of, results_csv`。`results_csv` 一開始是空白，完成三篩後才填入。**不要以檔名或資料夾名稱猜結果對應哪一組**。

## 2. 安裝工具與設定

建議把此資料夾放在兩專案外面：

```text
/workspace/Venessa/
├── RepresentativeSelection_v2/
├── SubspaceAD_/
└── RS_SubspaceAD_Batch/
    ├── batch_subspacead.py
    ├── subspacead_batch_config.json
    └── README_zhTW.md
```

請確認 `subspacead_batch_config.json` 中的：

- `subspacead_dir`: `/workspace/Venessa/SubspaceAD_`
- `val_root`: `/workspace/data/develop`
- `test_root`: `/workspace/data/develop_NG_list`
- `static_args`：已依你之前提供的實際三篩指令設定 `a1_adapted_final`、672、`rotate`×30、Top 0.5%、FPR-constrained 0.01、D1/D2 等

腳本會依每一組 Experiment Job **自動填入** `--train_root`、`--outdir`、`--categories`、`--seed`。這四項不可寫在 `static_args` 裡。

請勿在 Batch Config 額外加入 `--k_shot`，否則三篩可能只取訓練集的一部分；本工具會阻止此類錯誤設定。

注意：`--save_intro_overlays` 與固定熱圖參數可能使批次評估輸出大量影像。若只需要 CSV 指標，可先從 JSON 的 `static_args` 移除 `--save_intro_overlays` 和非必要的視覺化旗標；這不會更改 D1/D2 或分數的選樣／評估設定。

## 3. 已有七個三篩結果資料夾：直接綁定（不重跑）

假設每個資料夾含一個 `category_results.csv`，且名稱為各選樣 Mode：

```text
/workspace/my_7_results/
├── random_only/<三篩自動產生的子資料夾>/category_results.csv
├── coverage_only/.../category_results.csv
├── residual_only/.../category_results.csv
├── random_residual/.../category_results.csv
├── coverage_residual/.../category_results.csv
├── random_gate/.../category_results.csv
└── coverage_gate/.../category_results.csv
```

**先預覽：**

```bash
cd /workspace/Venessa/RS_SubspaceAD_Batch
python batch_subspacead.py bind \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --results-root /workspace/my_7_results \
  --classes class1 --seeds 42 --k 8
```

**確認後更新 v2 Manifest 並產生報表：**

```bash
python batch_subspacead.py bind \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --results-root /workspace/my_7_results \
  --classes class1 --seeds 42 --k 8 \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2 \
  --execute
```

若七個資料夾不是以 Mode 命名（例如你自己命名 `result1`、`2026_11_30_xxx`），請用 `--mapping-csv`，參考隨附的 `manual_result_mapping_example.csv`。CSV 使用下列欄位：

```csv
mode,class_name,seed,k,results_csv
random_only,class1,42,8,/workspace/my_7_results/result1/category_results.csv
coverage_only,class1,42,8,/workspace/my_7_results/result2/category_results.csv
```

可寫七列，或改成使用 `job_id,results_csv` 避免自訂 Profile 的命名歧義。

執行：

```bash
python batch_subspacead.py bind \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --mapping-csv /workspace/my_result_mapping.csv \
  --k 8 --classes class1 --seeds 42 \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2 \
  --execute
```

**重要：只有 K=8 的七份結果，只能得到 K=8 的七組比較點，無法畫完整 K=0/2/4/6/8 的三篩曲線。** 其他 K 尚未測試的點會維持缺值；要畫完整曲線必須再執行那些 K 的 Snapshot。

如果 Gate 最終只接受 K=5，請使用 `--k final`（預設）對應各 Mode 真正達到的最高 K，並在報表保留實際 K 值；不要假裝已達 K=8。

## 4. 自動跑七組最終結果（每個 Mode 一次）

先預覽：

```bash
python batch_subspacead.py run \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --config subspacead_batch_config.json \
  --classes class1 --seeds 42 --k final
```

先實際測一組：

```bash
python batch_subspacead.py run \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --config subspacead_batch_config.json \
  --classes class1 --seeds 42 --k final \
  --limit 1 --execute --no-analyze
```

確認一組成功後，跑七種模式最後的 K：

```bash
python batch_subspacead.py run \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --config subspacead_batch_config.json \
  --classes class1 --seeds 42 --k final \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2 \
  --execute
```

已經有 `results_csv` 且檔案有效的工作會直接略過。若三篩在生成 CSV 後、回填 Manifest 前意外中斷，重新執行也會嘗試從該工作目錄找回已完成的結果。

## 5. 自動跑所有 K、Mode、Seed、Class

```bash
python batch_subspacead.py run \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --config subspacead_batch_config.json \
  --all-k \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2 \
  --execute --continue-on-error
```

這裡沒有指定 `--classes`、`--seeds`、`--modes`，所以會從 `downstream_jobs.csv` 選取全部已達成的 K Snapshot。每組輸出分別放在：

```text
outputs/v2_core_comparison/
├── subspacead_results/<job_id>/<SubspaceAD 自動產生的子目錄>/category_results.csv
├── subspacead_logs/<job_id>__*.log
├── downstream_jobs.csv           # 逐次回填 results_csv
├── downstream_imported.csv       # 匯入後的 FPR / Recall / AUROC 等
├── experiment_summary.csv
└── reports/class1/
    ├── K_vs_test_recall.png
    ├── K_vs_test_fpr.png
    ├── K_vs_test_auroc.png
    └── experiment_report.pdf
```

每個工作都有獨立輸出路徑。程式不會因同一個 Mode 不同 K 而覆寫既有 `category_results.csv`。

## 6. 若只想重新彙整報表

```bash
python batch_subspacead.py analyze \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison \
  --selector-root /workspace/Venessa/RepresentativeSelection_v2
```

這會呼叫 **RS v2 已存在的** `scripts/analyze_results.py`，不會執行三篩。

## 7. 注意事項

- 只能自動處理 `downstream_jobs.csv` 中 `status=reached` 且具有有效 Training Snapshot 的工作；無法替不存在的 K 自動建立訓練集。
- 如果 Test Set 沒有正常影像，FPR、AUROC 可能無法評估；務必檢查三篩每組的 `dataset_counts.csv`。
- 不要將不同的 Validation / Test 資料混在同一個比較實驗；腳本的固定 Config 是為了確保所有三篩評估使用相同設定。
- 正式報告裡請區分最終測試指標與反覆調參用的驗證指標。
- 腳本沒有背景排程能力。必須在 Server 終端啟動並持續運行，或自行使用 `tmux`／叢集排程。
- 如果你要一次執行全部 29+ 個完整 Rotate × 30 三篩工作，請先確認 H100 的可用時間與輸出磁碟空間。
- 程式執行前請先 `plan`／`run`（不加 `--execute`）確認操作範圍。只有 `--execute` 才執行計算或修改 `downstream_jobs.csv`。

## 8. 測試

```bash
python -m unittest discover -s tests -v
```

測試使用假 SubspaceAD 腳本，不會消耗 DINO GPU 資源。
