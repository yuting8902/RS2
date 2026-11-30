# v2 Validation / 交付驗證

## 本地（無 H100）

- 在本地專案上執行 `python -m pytest tests -q`。
- 目前已涵蓋原 v1 測試與 v2 測試：PCA、Coverage、Label Safety、Resume、Bootstrap、七種 Mode、兩種 Residual Gate、三種 Stage 1 Scores、自動 K、Rotation 統計量（Fake Feature）、獨立三篩 CSV 匯入、PNG/PDF 報表、七模式 Experiment Runner 整合。
- 不會在本地聲稱真實 AnomalyVFM/DoRA Checkpoint 能載入或 H100 效能已通過。

## 公司 Server 必做

1. `python scripts/check_environment.py`
2. `python scripts/smoke_test.py`
3. `python main.py --dry-run --classes <class>`：檢查資料量、重複影像及 split。
4. `python scripts/test_extractor.py --image <normal.jpg>`：確認 2304×1024 Features。
5. `python scripts/test_pca.py`：確認 PCA 數值。
6. `python scripts/benchmark_coverage.py --device cuda`：確認 Chunk、Peak VRAM、相似度精度。
7. `python main.py --classes <small_class>`：先測七種之一，確認 `logs`、K Snapshots、正確的 Accept／Reject。
8. `python scripts/run_experiments.py --classes <small_class>`：核對 7 模式和 `.csv`。
9. Rotation `enabled=true, count=30`：核對本地影像與原三篩統計上的 PCA；本版旋轉隨機樣本固定，不等於原執行歷史的隨機角度。
10. 手動跑 SubspaceAD_ 並填 `downstream_jobs.csv/results_csv`，匯入後檢查 Test FPR／Recall／AUROC。

## 可能需要注意

- 真實 PCA Fixed 600 必須不超過有效數值秩。
- `R_good` 應與初始訓練、候選、val/good、Test 完全分開。
- 類別中有未確認正常的 Candidate，不應把 Unknown 當成 Verified Good。
- v2 有新的 Config 與 Output 格式，建議獨立解壓新目錄，保留 v1 程式與原有輸出。
- 每個 Experiment Runner 只規劃 Selection；**絕不自動執行三篩**。
