# RepresentativeSelection v2 — 變更摘要

v2 由已提供的 `RepresentativeSelection_v1_complete.zip` 原始碼直接升級。

### 新功能

- 增加 B1 `random_residual` 與 B2 `coverage_residual`：Mean／P90／High-error Ratio，候選池可信正常資料校準 Initial／Dynamic Quantile，不需 R_good。
- Stage 1 Mean／Top-K／Tail-aware Score（共用原 Exact Max-Similarity Cache）。
- PCA Training 可選 deterministic torchvision `RandomRotation(degrees=(0,345)) × 30`，包含按需旋轉 Feature Cache 與 Sufficient Statistics；被 Reject 的 Trial Stats 會釋放。
- 自動 K Checkpoints（分成四區間，或固定間隔／自訂清單），包含 Bootstrap、拒絕不計 K。
- 多 Mode／Class／Seed、具名 Profile 的 Experiment Runner；無需跨 K 重複選樣。
- 獨立 val/good PCA Reconstruction Evaluation、外部三篩 `category_results.csv` 匯入、比較曲線與 PDF Report。
- 每個 Job 的 Config Snapshot、接受／拒絕紀錄與完全可追溯的 CSV。

### 安全與相容性

- 舊五個 Mode 仍可使用，`two_stage` 是 `coverage_gate` 的別名。
- 若未提供 R_good，非 PCA Gate 方法不再錯誤要求 Reference Set。
- `residual_only` High-error Ratio 不再必須從 R_good 校準。
- 分類別資料完整性、Resume 指紋與 H100 Exact Chunked Coverage 皆保留。
- v2 請獨立解壓，不覆寫 v1。原始 Feature Cache 的識別規則因 v2 的 Rotation 分離可能變更，不保證與舊 Cache 直接命中。

### 不包含

- PCA Gain-only、Batch Selection、直接執行 SubspaceAD_、以目前測試結果挑門檻的自動化流程。

### 尚需 Server 驗證

- H100 下真實 A1 checkpoint 載入、GPU GEMM，Rotation 的特徵與 PCA 統計數值對齊原三篩。
- 長時間、多類別、大型候選池的 I/O／VRAM／SSD 空間。
