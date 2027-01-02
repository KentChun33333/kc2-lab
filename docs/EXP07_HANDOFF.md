# Exp 07.5 · 四層共享 LoRA 修正交接

**從 `kc2-lab` 開始。** 基準為 `3d8abb2d76e6f2eb17086f37b111395407a1d6f7`。這是修正前的 commit。本文描述其後的工作樹變更。07.3、07.4 記錄當時的設計與缺陷，執行參數以本文和目前腳本為準。

**驗收邊界**　CPU 縮小模型已通過回歸測試。正式 OCC-4B 的品質、峰值 VRAM、延遲及不同硬體上的數值誤差仍待量測。舊版全層 M1 的分數不能當成新版四層實驗的結果。

## 1. 同步方式

共用工作樹的 agent 先檢查 `git status --short`，若已具備下列變更，直接跑第 3 節。另一個 checkout 可取得包含全部十個檔案的提交，或使用隨交接提供的 `kc2-exp07-fixes.patch`。若有局部修正或未提交變更，先比對差異，保留本地工作。

```bash
# 在接收端儲存庫根目錄，將 PATCH 設為收到的檔案路徑
git status --short
git apply --stat "$PATCH"
git apply --check "$PATCH" && git apply "$PATCH"
git diff --check
```

| 同步檔案 | 必須一起保留的行為 |
| --- | --- |
| [train_eval_occ4b_m1.py](../scripts/train_eval_occ4b_m1.py) | LoRA A/B 配對、門控、分輪狀態、checkpoint 鍵名與值驗證、評測輸出 |
| [two_tier_kv_occ4b_eval.py](../scripts/two_tier_kv_occ4b_eval.py) | 快取分支隔離、各輪 KV 的抽取與覆寫、路由聚合 |
| [run_e2e_eval_suite.sh](../scripts/run_e2e_eval_suite.sh) | 訓練與重載兩條路徑的 CLI、上傳依賴、輸出檔名和本機測試 |
| [exp07_data.py](../scripts/exp07_data.py) | 訓練和分析共用的資料指紋。遠端兩條路徑都需要此檔 |
| [analyze_exp07_matrix.py](../scripts/analyze_exp07_matrix.py) | 驗證資料與配置、配對分析、依文件分組的 bootstrap |
| [prepare_m1_datasets.py](../scripts/prepare_m1_datasets.py)、[prepare_independent_test.py](../scripts/prepare_independent_test.py) | 訓練與歷史集準備、獨立集篩選、題數不足時停止寫入 |
| [test_exp07.py](../scripts/test_exp07.py) | 九項離線回歸測試 |
| [README](../README.md)、本文件 | 執行入口與驗收紀錄 |

單用 `git diff` 會漏掉未追蹤檔。交接包不含資料、權重、雲端設定、Modal 腳本或歷史 HTML。實際跑模型前，另確認本機 `artifacts/datasets/` 和需要的 checkpoint 已就緒。

## 2. 哪些行為改了

| 項目 | 新預設與驗收條件 |
| --- | --- |
| 權重 | `m1_loop_only` 在 L16–19 掛 16 對 LoRA A/B，各投影跨輪重用。預設 `--lora-r 16 --loop-rank 0`，另訓練 α、β。正式 OCC-4B 預期 2,654,210 個可訓練參數。對照組用 `ref_loop_only`。 |
| 快取 | `--loop-cache per_pass` 讓每個額外輪次在請求的 `_kc2_passes` 保存獨立 KV、卷積與線性 recurrent state。改變 T 時重新 prefill。路由與解碼各自複製狀態，連列表中的張量也必須隔離。 |
| 壓縮與代價 | 抽取、Pool、Splice 和重載按同一組 `(pass, layer)` 順序處理。L19 每多跑一輪多一條 Full Attention KV，T=1/2/3 分別有 8/9/10 條。跨深度比較請看 `avg_active_kv_slots`，另量峰值 VRAM。槽位數不含線性狀態與其他常駐副本。 |
| 路由 | `--route-reduce mean` 對每層的多輪投票先平均，再跨層加總。L19 在 T=2 仍會執行兩次，兩票合計只占一層。另支援 `first`、`last`、`sum`。 |
| 相容性 | 可用 `--loop-cache shared --route-reduce sum` 做舊策略消融。快取複製也已修正，不能保證逐位重現歷史數字。舊 checkpoint 的 `.tail_layer.` 鍵名在載入時轉換，原檔不變。 |

## 3. 接收端驗收

從 repo 根目錄執行。需要 PyTorch、PEFT、safetensors 和支援 Qwen3.5 的 Transformers。下列指令不會配置雲端 GPU。

```bash
bash -n scripts/run_e2e_eval_suite.sh
bash scripts/run_e2e_eval_suite.sh check
python3 scripts/test_exp07.py -v
bash scripts/run_e2e_eval_suite.sh run --arm ref_loop_only --lora-r 8 --preset 120 --kv both --dry-run
bash scripts/run_e2e_eval_suite.sh run --arm m1_loop_only --lora-r 8 --preset 120 --kv both --eval-also-t1 --dry-run
```

- `check` 應印出 `KC2_E2E_CHECK_PASSED`。沒有資料時會跳過本機資料稽核，請區分 SKIP、WARN 和通過。獨立測試應顯示 `Ran 9 tests` 與 `OK`。
- 兩組預覽都應顯示 `--adapter-scope loop_only --loop-formula interp`、`--loop-rank 0`、`--loop-cache per_pass` 和 `--route-reduce mean`。Rank 8 是配對實驗建議值。
- 如果 A 或 B 被凍結、分支缺少某輪 KV、同 ID 換了題目，測試應能攔下。路由測試以可預測的票值檢查每層平均。小模型端到端測試使用代用 tokenizer，分數只驗證程式路徑。

### 快取誤差紀錄

CPU、隨機初始化 32 層 Qwen3.5、hidden size 32、Rank 4、seed 5、α=0.25、β=−0.2。對 token ID 0–9 比較一次完整前向與分段前向。表中為修正後所有位置 logits 的最大絕對差，測試使用 `rtol=1e-5, atol=1e-6`。不同環境以測試容差判斷。

| T | 每段最多 9 tokens | 每段最多 4 tokens | 逐 token |
| --- | ---: | ---: | ---: |
| 1 | 5.96e-8 | 1.19e-7 | 1.27e-7 |
| 2 | 7.82e-8 | 1.19e-7 | 1.19e-7 |
| 3 | 1.04e-7 | 1.19e-7 | 1.12e-7 |

## 4. 資料與結果相容性

1. `--eval-preset` 選 48、120、200 時依指定題數找檔。明確傳入的 `--eval-file` 優先，仍檢查題數。自訂集要用 `--eval-preset custom --eval-file ...`。
2. 48 和 120 題包有 48 個同名 ID，各自指向不同內容。配對需驗證 `dataset_sha256` 和 `task_sha256`。舊檔缺指紋時預設拒絕。只有獨立確認來源後才用 `--allow-legacy`，此時只核對檔名、ID 與 suite，輸出保留 `unverified_legacy`。
3. 舊 200 題包有 121 題超過 30,000 字元。按原條件排除舊題後，本機 HotpotQA 只剩 7/50 題。建包器現在會停止，舊包仍保留。字元上限與 5,600 token 截斷是不同限制。檢查 `original_ctx_tokens`、`n_ctx`、`truncated` 和 `by_truncation`。這些欄位無法證明答案依據仍在輸入內。

## 5. 下一輪正式實驗

先用相同 Rank、模型、精度和 120 題包跑第 3 節的兩組設定。比較同一份 M1 的 `eval`（T=2）和 `eval_t1`（T=1），再比較獨立訓練的四層對照。Full KV 與 Pool 分開報告。若用不同檔案測深度，另行核對 checkpoint 身分。分析器不會證明兩個檔案使用了同一份權重。

將 `REF_JSON`、`M1_JSON` 設為實際結果路徑。兩組都跑 `--kv both` 時，兩個 reference 參數指向同一份結果。

```bash
python3 scripts/analyze_exp07_matrix.py \
  --eval-dataset artifacts/datasets/public_longctx_eval_120.jsonl.gz \
  --ref-full "$REF_JSON" --ref-pool "$REF_JSON" --m1-t2 "$M1_JSON"
```

保留執行設定、程式版本與原始逐題 JSON。記錄每項任務分差、配對信賴區間、延遲與峰值記憶體，尤其要確認新增的分輪狀態對實際容量的影響。
