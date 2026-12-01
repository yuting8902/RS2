# RepresentativeSelection v2 — 獨立兩階段正常樣本選取與研究實驗平台

> **本專案與既有 SubspaceAD_ 三篩完全獨立。** 不 Import、修改或執行 `SubspaceAD_`。只用相容的本地 DINOv2、DoRA 權重與相同的 PCA 數學設定；三篩輸出由你自行執行後匯入。
>
> 本版以已經在 H100 Server 上執行成功的 v1 原始碼為基礎升級，並保留 `python main.py --classes class1` 介面。請**不要直接覆寫公司 Server 的 v1 資料夾**。v2 ZIP 將解壓為獨立資料夾。

## 0. 執行前重要提醒

- **已測試**：無權重、CPU 合成特徵的演算法／整合測試及模擬 SubspaceAD CSV 的匯入與圖表。
- **未在此環境測試**：真實 `anomalyvfm_dinov2.pkl`、H100／CUDA、與公司三篩程式逐特徵或逐 PCA 數值比對。請在正式實驗前執行 `scripts/test_extractor.py`、`scripts/test_pca.py`、`scripts/benchmark_coverage.py`。
- Stage 1 使用 **所有原始影像 Patches**，Cosine Matrix 採 Chunked GPU，FP16 是數值近似；大量候選的完整 Max Similarity Cache 需要大量 SSD（5,000 張／單一 Class 的 FP32 Cache 估計約 214.6 GiB，等價十進位約 230.4 GB）。Auto 模式若無足夠磁碟空間，對非常大的 Class 會**明確拒絕**可能極慢的 Stream Run，而非盲目執行。
- Stage 2 Rotation 的**角度分布與 PIL torchvision 操作**對齊三篩 `RandomRotation(degrees=(0,345))`，但以 Image Digest + Seed 固定旋轉樣本，**不聲稱與三篩過往執行使用完全相同的隨機角度序列**。適合研究選樣一致性；正式需實測對齊。
- 只可自動加入 **verified_good/dataset_good** 影像。`assume_candidates_verified_good` 僅可在你已獨立確認候選全部正常時開啟；模型判定正常不等於 Ground Truth 正常。

## 1. 資料夾與 Config

請先編輯 `configs/paths.yaml` 的外部路徑。

```text
/workspace/data/
├── develop/
│   ├── class1/train/good/{images}
│   ├── class1/val/good/{images}
│   └── class2/...
├── candidates/
│   ├── class1/{images}
│   └── class2/{images}
└── R_good/
    ├── class1/good/{images}    # 相對路徑由 reference_subdir 控制
    └── class2/good/{images}
```

選樣程式逐 Class 獨立建 PCA／Coverage／Gate，禁止相同圖檔位元組跨 Initial、Candidate、R_good、Validation。`reference_good_root` 僅對 `random_gate`、`coverage_gate`／`two_stage` **強制要求**。其他 Mode 可設為 `null`。`validation_good_root` 也是選配；若提供，將用於獨立於 Gate 的 **PCA 診斷曲線**（不是最終 Test）。正式 Test Good／Bad 留在三篩中使用。

`configs/paths.yaml` 已預設：

- `/workspace/model_weight/dinov2_vitl14_reg4_pretrain.pth`
- `/workspace/Venessa/dinov2`
- `/workspace/Venessa/AnomalyVFM_/pretrained_models/anomalyvfm_dinov2.pkl`

這些檔案必須在 Server 真正存在，專案內不包含權重。

## 2. 七種 Mode

| Stage 1 Proposal | 無 Gate (A) | Residual Gate (B) | PCA Improvement Gate (C) |
|---|---|---|---|
| Random | `random_only` | **`random_residual`** | `random_gate` |
| Coverage | `coverage_only` | **`coverage_residual`** | `coverage_gate` (`two_stage` 舊名稱) |
| Residual Ranking | `residual_only` | — | — |

- A1 `random_only`：Random 直接接受。
- A2 `coverage_only`：Greedy Coverage 直接接受。
- A3 `residual_only`：初始 PCA **一次**固定 Residual Ranking，取前 K；其 Metric 仍使用 v1 相容的 `stage2.gate_metric`。
- B1 `random_residual`／B2 `coverage_residual`：依當前 PCA 與候選原圖 Residual，使用候選池中**可信正常**影像分布的 Quantile 校準接受門檻；**不使用 R_good**。每次接受後更新 PCA；若啟用 `dynamic_quantile` 則重新校準。Metric 由 `residual_gate.metric` 設定。
- C1 `random_gate`／C2 `coverage_gate`：候選 Trial PCA Before/After 在**獨立 R_good** 上的 Gain，使用 `stage2.gate_metric` 和 `stage2.delta_min`。

**B 組的兩種 Residual 門檻**：

- Mean／P90：候選影像 Residual 分布的 `acceptance_quantile` 決定接受門檻。
- High-error Ratio：先用初始可信候選 Patches 的 `high_error_patch_quantile` 決定 **Patch Threshold**，再用候選影像的 High-error Ratio `acceptance_quantile` 決定 **Image Acceptance Threshold**。這兩個門檻不能混淆。

這些 Quantile 是可檢驗的代理規則，**不是已證明能預測 PCA 改善的最優門檻**。所有 Gate 一律保留 Accept／Reject／Pending，且 Reject 不更新 PCA 或 Coverage。

## 3. Stage 1 Score、PCA 與 Rotation

`configs/selection.yaml`：

```yaml
selection:
  mode: coverage_gate
  max_new_images_per_class: 8
pca:
  mode: fixed
  fixed_dim: 600
stage1:
  score: mean         # mean | topk | tail_aware
  topk_fraction: 0.10
  tail_gamma: 1.0
residual_gate:
  metric: mean        # mean | p90 | high_error_ratio
  threshold_policy: initial_quantile  # dynamic_quantile 可選
  acceptance_quantile: 0.75
stage2:
  gate_metric: mean  # PCA Improvement Gate；亦用於 A3 residual_only
augmentation:
  enabled: false
  method: rotate
  count: 30
```

Stage 1 始終用 **Original Patch Features**。Score 精確定義：

- `mean`：對每張參考影像的 Patch Coverage Gain 平均，再對參考影像等權平均。
- `topk`：每張參考影像只平均 Gain 前 `topk_fraction` 的 Patches，再對參考影像等權平均。
- `tail_aware`：每張參考影像以 `(1 - m_T(p) + 1e-8)^tail_gamma` 權重計算 Gain，再對影像等權平均。`tail_gamma=0` 退化成 Mean。

三者使用**相同的完整 Max-Similarity Cache**，跨分數的 `gain` 不可直接比較；決策 CSV 同時記錄可比較的 `common_mean_gain`。

Rotation 只影響 **所有 Mode 共用的 PCA Training Statistics**：Original + 30 次固定旋轉（需要時才提取／快取）。預設 `augmentation.cache_policy: accepted_only` 會釋放被拒絕候選的 Rotation 快取以避免 5,000 張試算造成磁碟暴增；`persistent` 保留全部快取但耗費較多磁碟。Stage 1／R_good／Val Good／Residual Candidate 的評估影像仍保持 Original。正式與三篩 `--aug_count 30 --aug_list rotate` 比較時開啟；v1 對照維持關閉。

## 4. 單一 Class 執行（保留 v1 介面）

```bash
cd /workspace/Venessa/RepresentativeSelection_v2
python scripts/check_environment.py
python scripts/smoke_test.py
python main.py --dry-run --classes class1
python scripts/test_extractor.py --image /workspace/data/develop/class1/train/good/example.png
python scripts/benchmark_coverage.py --device cuda
python main.py --classes class1
```

單一 Run 資料在 `outputs/<run_name>/`，包括 v1 格式的 `selected_only/`、`merged_training_set/`、`logs/class1/selection_decisions.csv`、`controller_state.json`、`summary.json`；新增 `training_snapshots/class1/checkpoints.csv` 和 `K000/` 等。

請為每組不同設定使用**新的** `experiment.run_name`，不要直接在已有已完成 Run 的同名資料夾覆蓋；Resume 有 Config／Data Fingerprint 防護。

## 5. Experiment Runner：一次選到最大 K，再輸出中途快照

編輯 `configs/experiments.yaml`，可指定七種模式、Seed 和 `mode_overrides`，不會擅自跑完整超參數笛卡兒積。**研究多種 Metric 或 Stage 1 Score 時，請改用具名 Profiles**，同一個 Mode 可建立多個不同設定並在圖中分開顯示，不會錯誤地併成同一條線。

另外附上 `configs/experiments_residual_metrics.yaml`（B1/B2 × Mean/P90/Ratio 共六組）與 `configs/experiments_coverage_scores.yaml`（A2/B2/C2 × Mean/Top-K/Tail 共九組）作為**選擇性範例**；它們不會在執行預設 `experiments.yaml` 時自動執行。範例：`python scripts/run_experiments.py --experiments configs/experiments_residual_metrics.yaml --classes class1`。

```bash
python scripts/run_experiments.py --classes class1 --dry-run
python scripts/run_experiments.py --classes class1
```

`checkpoints` 有三種設定：

```yaml
checkpoints:
  mode: auto            # auto | interval | explicit
  target_intervals: 4
  interval: 2
  values: [0,2,4,6,8]
  export_training_snapshots: true
```

- **Kmax=8** 自動：`0,2,4,6,8`。
- **Kmax=20** 自動：`0,5,10,15,20`。
- **Kmax=10** 自動：`0,3,5,8,10`。
- `interval`：每隔 N 張，最後一定包含 Kmax。
- `explicit`：列出想要的 K，始終包含 K=0 和 Kmax。

K 指新增且**正式接受**的累積影像數，**包括 Bootstrap**；不計提案 Reject／Pending。每個 Mode 只選樣一次到 Kmax；快照為該序列前 K 張，不重新選樣。若 Gate 選不到指定 K，`checkpoints.csv` 會記錄 `unreached`，不會虛構影像，必要時加入實際最後 K 節點。若 A 為空，K=0 不可建立 PCA，標為 `no_initial_images`。

輸出：

```text
outputs/v2_core_comparison/
  selection_runs/<mode>_seed<seed>_<hash>/
     logs/<class>/summary.json
     logs/<class>/selection_decisions.csv
     training_snapshots/<class>/K000/<class>/train/good/
     training_snapshots/<class>/K002/<class>/train/good/
     ...
  selection_runs.csv
  selection_diagnostics.csv        # 提案次序、Gain、Residual、PCA Delta
  checkpoint_manifest.csv
  selection_progress.csv
  pca_evaluation.csv             # val/good 的 Original Feature 診斷
  downstream_jobs.csv            # 給你人工執行 SubspaceAD_ 的 Job 清單
  reports/<class>/*.png
  reports/<class>/experiment_report.pdf
```

`pca_evaluation.csv` 對每個可達 K、每個 Mode，在同一 `val/good` 計算 Mean、P90、High-error Ratio；後者的 Patch Threshold 使用**初始訓練集**校準，對 K 保持固定。這是輔助診斷，不是最終獨立 Test。若 `validation_good_root: null`，不輸出 PCA 診斷曲線，但選樣仍可進行。

## 6. 三篩獨立執行與結果匯入

1. 選樣完成後打開 `outputs/<experiment_name>/downstream_jobs.csv`。
2. 對每筆 `status=pending_external_run`，使用其 `training_root` **自行**執行既有 `SubspaceAD_/main.py`。`baseline_reuse_of` 有值的 K=0 列可共用同一組三篩結果，不用重跑。
3. 固定 Val Root、Test Root、A1 DINO 參數、Rotate ×30、D1/D2、Top 0.5% 及 Threshold Policy。單個 Class 應限制三篩的 Category 與對應單類別 Training Root，避免無意中混入其他 Class。
4. 每個獨立三篩結果目錄中有 `category_results.csv`；將**精確檔案路徑**填入 `downstream_jobs.csv` 的 `results_csv`，或提供唯一包含該檔案的結果資料夾。**不要**在 `baseline_reuse_of` 列重複填結果。
5. 匯入並重畫報表：

```bash
python scripts/analyze_results.py \
  --experiment-root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison
```

結果存放 `downstream_imported.csv`、`experiment_summary.csv`、`reports/<class>/K_vs_test_recall.png`、`K_vs_test_fpr.png`、`K_vs_test_auroc.png` 和多頁 `experiment_report.pdf`。不存在的三篩測試結果會保留 `missing`，**不會填上假數值**。FPR 由 FP/(FP+TN)，Recall 由 TP/(TP+FN) 計算；若 Test 沒有 Normal，FPR 為 NaN，**不能宣稱 0% FPR**。

範例三篩指令（你必須調整 `--train_root` 和 `--outdir`）：

```bash
cd /workspace/Venessa/SubspaceAD_
python main.py \
 --dataset_name wafer \
 --train_root /workspace/Venessa/RepresentativeSelection_v2/outputs/v2_core_comparison/selection_runs/<RUN_ID>/training_snapshots/class1/K002 \
 --val_root /workspace/data/develop \
 --test_root /workspace/data/develop_NG_list \
 --feature_source anomalyvfm \
 --anomalyvfm_ckpt /workspace/Venessa/AnomalyVFM_/pretrained_models/anomalyvfm_dinov2.pkl \
 --anomalyvfm_variant a1_adapted_final --image_res 672 \
 --aug_count 30 --aug_list rotate \
 --img_score_agg mtopk --topk_frac 0.005 \
 --threshold_policy fpr_constrained --target_img_fpr 0.01 \
 --use_d1_denoise --use_d2_denoise \
 --outdir ./full_shot_results/<RUN_ID>_K002
```

這是**操作示例，不會由 RS 程式自動呼叫**。公司三篩仍使用自己的實際參數。正常測試資料（Test Good）需要與異常測試資料（Test Bad）同時存在，才能同時衡量 FPR／Recall；`target_img_fpr=0.01` 不保證 Test FPR 固定 1%。同一份 Test 若被反覆用來挑最好方法／門檻，就不能再視為完全獨立的最後驗證。

## 7. 測試與驗證

```bash
python scripts/smoke_test.py
python -m pytest tests -q
python scripts/test_pca.py
python scripts/benchmark_coverage.py --device cuda
```

`tests/test_v2.py` 驗證：七個 Mode、B1/B2 不用 R_good、Dynamic Gate、Mean/Top-K/Tail-aware、K 節點、自動匯出累積 Training Set、Rotate 31 倍 Patch 統計量（使用 Mock Features）、External CSV 匯入與多頁 PDF 報表。這些 **不能取代真實 DINO／Rotation／H100 資源的 Server Benchmark**。

## 8. 目前刻意不做

`pca_gain_only`、Batch Selection、直接呼叫 SubspaceAD_、未經驗證的 Approximate Nearest Neighbors 及完整 Test 推論，均不在 v2 範圍。

## 9. 關於 CPU / H100／磁碟空間

`Stage1` 預設 FP16 CUDA GEMM + FP32 Max-Similarity Cache；支援 `precompute` 和 `stream`，但 **Stream 在大量候選時會非常慢**，若單一 Class 超過 750 張且自動選中 Stream，v1 的保護機制仍會阻止執行。5000 張「所有 Class 合計」和「單一 Class 5000 張」計算需求差距極大，請先跑 Dry Run 與 Benchmark，再決定 Chunk／SSD 策略。

Cache 以內容及相關模型設定作為識別；修改 Config 裡的 Stage 1 Score 不需要重新提取 DINO Original Features 或重算 Max-Similarity（如資料集與特徵未變）。


## v2.1 Multi-class combined training sets

詳見 [README_MULTICLASS_zhTW.md](README_MULTICLASS_zhTW.md)。`run_experiments.py` 現在預設另外產生 `combined_training_sets/`、`combined_jobs.csv`，每個 mode/seed/K 都可以整份七類 Training Root 交給 Batch v2；所有選樣計算仍以 Class 為單位。
