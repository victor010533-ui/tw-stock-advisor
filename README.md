# 台股策略機器人：每日觀察股 + 波段回測

用 FinMind 免費資料（日K、三大法人、融資融券）回測台股波段策略，計入手續費、證交稅與滑價，並切分樣本內／樣本外。

## 快速開始

```bash
pip install -r requirements.txt
# （選填）有 FinMind token 額度較高：Windows PowerShell 用 $env:FINMIND_TOKEN="你的token"
python scripts/run_backtest.py
```

第一次執行會下載資料到 `data_cache/`（之後重跑直接讀快取），報告輸出在 `reports/`：

| 檔案 | 內容 |
|---|---|
| `報告.md` / `績效摘要.csv` | 各策略樣本內、樣本外績效，與 0050 買進持有比較 |
| `*_交易明細.csv` | 每筆交易的進出場日、價格、損益、出場原因 |
| `*_樣本內參數掃描.csv` | 樣本內各參數組合的績效（用來看參數是否穩定）|
| `權益曲線.csv` | 每日資產淨值 |

常用參數：`--stocks 2330 2317`、`--split 2023-01-01`、`--fee-discount 0.28`、`--lot-size 1000`（整張）、`--max-positions 5`、`--no-grid`。


## 每日觀察股機器人（不下單，只給建議）

```bash
python scripts/daily_advisor.py --no-telegram     # 收盤後跑（建議 21:00 後，法人與融資資料才齊）
python scripts/similar_case.py 2330               # 任一檔股票的相似情境回測
python scripts/similar_case.py 3231 --signal 量增突破
```

第一次執行會回補約 90 個交易日的全市場資料（證交所＋櫃買，每天 4 次請求、間隔 3 秒，約 20~30 分鐘），之後每天只抓當天。

| 機器人 | 程式 | 做什麼 | 資料 |
|---|---|---|---|
| 掃盤員 | `twbot/advisor/scanner.py` | 全市場普通股：量增突破、法人連買、投信認養、多頭排列、回測月線、營收年增 ≥20%，挑 30 檔 | 證交所/櫃買官方（免費） |
| 大盤濾網 | `twbot/advisor/regime.py` | 加權指數與月線/季線、站上月線家數 → 多頭 5 檔、盤整 3 檔、空頭 1 檔且門檻提高 | FinMind TAIEX |
| 風險標記 | `twbot/advisor/risk.py` | 處置股直接排除；注意股、成交值偏低、14 天內除權息、月線乖離 >15%、漲停 → 標記扣分 | 證交所/櫃買 OpenAPI |
| 財報員 | `twbot/advisor/fundamentals.py` | 月營收年增、近 3 月、創 12 月新高；近四季 EPS、毛利率年變化、營益率、負債比、流動比、營業現金流 → 0~100 分 | FinMind 個股 |
| 回顧員 | `twbot/advisor/reviewer.py` | 相似情境回測 + 同訊號回測 + 既有策略引擎回測 | FinMind 個股（2012 起，自行還原權息） |
| 分析師 | `twbot/advisor/analyst.py` | 總分 = 技術 35% + 財報 25% + 歷史 40% − 風險扣分；給進場區間、停損、目標、最長持有 | — |
| 錯殺反彈 | `scanner.scan_rebound`、`analyst.evaluate_rebound` | 不受大盤限制：近 3 日超跌（20 日跌 ≥15% 或 5 日跌 ≥8%、RSI<32、月線乖離 <-8%）＋止跌紅K或法人回補＋月營收不衰退；總分 = 技術 25% + 財報 35% + 歷史 40%（看 10 日），≥60 最多 3 檔；停損放近 10 日低點下方、目標回月線、持有 ≤20 日 | 同上 |
| 觀望名單 | `twbot/advisor/watchlist.py` | 差門檻 10 分內的順勢股、反彈分 ≥50 的超跌股留在 `history/watchlist.csv` 最多 15 天，每天寫出「還差什麼」，達標升級、跌破停損或 5 天沒再入選就移出 | — |
| 詳細網頁 | `twbot/advisor/html_report.py`、`news.py` | 每天一頁 HTML：入選理由白話說明、相似情境表、最像的歷史時點、出場規則比較、財報拆解、近 3 日新聞（FinMind，標題粗判利多/利空）；推到公開 repo `tw-stock-reports` 的 GitHub Pages，Telegram 附連結（需 Secret `PAGES_TOKEN`） | FinMind 新聞 |
| 報告 | `twbot/advisor/report.py` | `reports/daily/日期.md`、Telegram 推播；推薦紀錄寫到 `history/picks_log.csv`（之後做績效檢討） | — |

### 相似情境回測怎麼算（`twbot/advisor/similarity.py`）

1. 每天算 16 個特徵：5/20 日漲幅、月線乖離、月季線差、月線斜率、量比、60 日位置、RSI、ATR%、法人 5 日買超比、法人連買天數、投信買超比、融資 5 日增減、大盤 20 日漲幅與趨勢、月營收年增（用公布日對齊，不偷看）。
2. 用該股自己的歷史做穩健標準化，取距離最近的 40 個時點；選中一天後前後 10 天不再選（避免同一波行情重複算），且不使用與今天重疊的未來資料。
3. 每個時點都假設「隔天開盤買進」，統計之後 5/10/20/40/60 日的勝率、平均、中位數、P10/P90（已扣手續費、證交稅、滑價約 0.785%），以及 20 日內最大回檔/最大漲幅。
4. 出場規則格點：停損 5/7/10% × 停利 8/12/20%/不設 × 最長 10/20/40/60 日，逐筆模擬（跳空跌破停損以開盤價出場、同日碰到停損停利保守算停損），以「平均報酬 + 0.25×P10 下檔」挑最佳規則。
5. 「同訊號」模式只比對歷史上出現相同掃盤訊號的日子。

注意：樣本數少於 12 次不給規則；48 組規則挑最好的一組有過度擬合風險，請搭配樣本數與 P10 一起看。

### 自動排程（GitHub Actions，免費）

`.github/workflows/daily_advisor.yml`：週一到週五台灣時間 21:30 執行，資料快取放 actions cache，報告與推薦紀錄 commit 回 repo。
在 repo 的 Settings → Secrets and variables → Actions 新增：`FINMIND_TOKEN`（建議，到 finmindtrade.com 免費註冊）、`TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID`。

### FinMind 用量

每天約：財報 30 檔 × 4 次（有快取 3~7 天）＋ 深入回顧 12 檔 × 3~6 次。第一天約 150~200 次，之後大多讀快取。免費未註冊每小時 300 次、註冊後 600 次。

## 波段策略回測

### 策略

1. **inst_follow 法人連續買超**：外資＋投信連續 N 日買超且買超量夠大、站上上揚月線、融資沒有暴增 → 進場；跌破 MA10/MA20 或法人連 2 日賣超 → 出場；停損 8%、最長持有 20 日。
2. **breakout 量能突破**：收盤創 20/55 日新高、量 ≥ 均量 1.5/2 倍、MA20 > MA60、當日漲幅 < 9% → 進場；跌破 MA20 出場；停損 7%、最長 30 日。

## 回測假設

- 收盤後產生訊號、隔日開盤成交（不偷看未來）；開盤漲停買不到、跌停賣不掉順延。
- 成本：手續費 0.1425%（可設折扣，最低 20 元）、賣出證交稅 0.3%、單邊滑價 0.1%。
- 資金平均分給最多 N 檔，預設零股（`--lot-size 1`）。
- 股價還原：優先用 FinMind 還原股價（免費版拿不到）；拿不到時用除權息、分割、面額變更、減資資料自行向後還原，並以 ±10% 漲跌幅限制偵測未記錄的跳空（見 `twbot/data/adjust.py`）。
- 樣本內只用來挑參數（以夏普值），樣本外用同一組參數驗證。

## 已知限制

- 股票池用「現在」的權值股名單，有倖存者偏差，報酬會偏樂觀。
- 零股流動性、盤中成交、大額衝擊成本沒有模擬。
- 只做多，不含融資、放空、當沖。

## 程式結構（方便後續擴充）

```
twbot/
  config.py           交易成本、預設股票池
  data/finmind.py     FinMind API + CSV 快取
  data/loader.py      整理成每檔一張表（價、法人、融資券）
  data/adjust.py      自行還原股價（除權息/分割/減資）
  strategies/         策略：generate(df) → entry/exit/score，回測與每日選股共用
  backtest/engine.py  投組回測引擎
  backtest/metrics.py 績效指標
scripts/run_backtest.py 一鍵回測
scripts/daily_advisor.py 每日觀察股
scripts/similar_case.py 單檔相似情境回測
twbot/market/        證交所/櫃買全市場資料與本地倉庫
twbot/advisor/       掃盤、財報、回顧、分析、風險、大盤、報告
tests/                單元測試（模擬資料，不需網路）
```

下一階段：事件提醒（法說會、營收公布）、持股追蹤（停損/目標檢查）、績效檢討（用 history/picks_log.csv）、新聞情緒。

## 策略實驗室（大量回測找高勝率策略）

`scripts/strategy_lab.py` 一次回測 15 種台股日線策略（突破、均線糾結、布林收縮、強勢拉回、RSI2 超跌、跳空、漲停隔日、法人連買、投信作帳、融資減價漲、族群輪動、權值股帶動…），
每種策略試約 90 組出場規則（停損×停利×持有天數），只在樣本內（2022 年前）挑規則，樣本外（2022 年起）驗證；
報告以勝率排序，同時列每筆期望值、賺賠比、隨機進場基準、組合年化與最大回撤。結果在 `reports/strategy_lab/summary.md`。
GitHub Actions：「策略實驗室（大量回測）」。資料：FinMind 每檔 3 個請求，存在 Actions 快取 `twlab-`。
