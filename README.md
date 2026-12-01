---
title: Booking Chatbot Poc
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.29.1
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
---

# Booking Chatbot POC

模擬髮廊預約與諮詢情境的客服 Chatbot POC。採用「**Router ＋ 專責 Agent**」架構，結合 Gemini API、LangGraph、MCP 與 SQLite，並支援 Gradio 網頁與 LINE 官方帳號雙介面。

- **線上 Demo（Gradio）**：[https://huggingface.co/spaces/xuen0901/booking-chatbot-poc](https://huggingface.co/spaces/xuen0901/booking-chatbot-poc)
- **原始碼**：[https://github.com/jimmy40901/booking-chatbot-poc](https://github.com/jimmy40901/booking-chatbot-poc)
- **LINE 版**：目前僅限本機執行，實作細節見下方折疊區塊

## 核心亮點

- **雙架構意圖分流**：由 Router 判斷意圖，一問一答的諮詢交由 **FAQ Agent（Tool Calling ＋ RAG）**，多步驟預約交由 **Booking Agent（LangGraph 子圖）** 控管狀態與分岔流程。
- **不讓 LLM 決定事實**：營業時間、價格、預約紀錄與預約草稿統一由 **SQLite** 管理；日期換算與空位檢查（每天上限 5 位、同日多項服務視為同一次到店、禁止重複預約、公休／額滿建議最多 3 個替代日期）皆由 Python 執行，預約回覆採程式模板生成。
- **工具與主程式解耦**：營業時間、價格查詢與 FAQ 檢索皆獨立抽離至 **MCP Server**，主程式透過 MCP Client 呼叫，一句話內的多個工具呼叫共用同一次連線。
- **動態身分與多介面擴充**：依新客／一般舊客／熟客動態調整 System Prompt；Gradio（含 `ADMIN_TOKEN` 保護的管理後台）與 LINE 共用同一套核心流程，新增介面不需改動既有 Agent。
- **量化檢索評估**：以 30 題評估題進行盲測，Top-1 命中率 **87.5%（21/24）**、Top-3 命中率 **100%（24/24）**，並明確紀錄系統限制。

## 展示

**工具呼叫（經由 MCP 查詢價格）**

![查詢剪髮價格](assets/01-price-mcp.png)

**一句話觸發多個工具呼叫**

![同時查詢染髮與燙髮價格](assets/02-two-tools.png)

**範圍外拒答，不編造答案**

![詢問 FAQ 沒有的內容](assets/03-no-guess.png)

*以上三張為 Gradio 網頁介面；回覆內容由 LLM 生成，每次可能略有不同。*

**LINE：聊天室內預約，第一次預約時詢問姓名**

<img src="assets/04-line-booking.jpg" width="360" alt="LINE 預約對話：追問日期、詢問姓名、預約成功；再預約洗髮時安排在同一次到店">

*LINE 目前僅限本機執行，畫面為測試資料。同一天加預約第二項服務時，系統視為同一次到店。*

## 系統架構

```text
使用者
  ├─ Gradio 網頁（客服頁、管理後台）
  └─ LINE 官方帳號（Webhook 驗簽；目前僅限本機）
        │
        ▼
┌──────────────┐
│    Router    │  Gemini 判斷意圖：faq 或 booking
└──────────────┘
        │
        ├── faq ──────▶ FAQ Agent ──▶ ask()
        │                              ├─ 動態 System Prompt（依客戶身分）
        │                              └─ Gemini Tool Calling
        │                                    │
        │                            MCP Client（stdio）
        │                                    ▼
        │                            MCP Server（獨立行程）
        │                              ├─ check_opening_hours ─▶ SQLite
        │                              ├─ check_service_price ─▶ SQLite
        │                              └─ search_faq ─▶ Embedding ＋ 餘弦相似度（50 筆 FAQ）
        │
        └── booking ──▶ Booking Agent ──▶ booking_app（LangGraph 子圖）
                                           ├─ 提取服務與日期（Gemini；結果由 Python 驗證與換算）
                                           ├─ 狀態持久化：預約草稿（服務、日期）寫入 SQLite
                                           ├─ 資訊不足：追問服務或日期
                                           ├─ 查空位（SQLite：公休、額滿、重複預約）
                                           ├─ 可預約但沒有姓名：詢問姓名
                                           ├─ 可預約：寫入預約（單一 SQL 原子寫入）
                                           └─ 不可預約：清空異常欄位並建議改期
                                              （預約回覆為程式模板，非 LLM 生成）

所有對話皆寫入 SQLite（對話紀錄），供管理後台檢視
```

系統在邏輯上分為四層：**資料層**（SQLite、FAQ 與向量檔）、**工具層**（MCP Server）、**能力層**（`ask`、`booking_app`）、**調度層**（Router 與兩個 Agent）；介面（Gradio、LINE）位於最上層與調度層對接。下層不依賴上層，因此新增 Agent 或介面時皆不需改動既有流程（程式碼目前主要集中在 `app.py`）。

## 技術選擇

- **LLM / Embedding**：Gemini API（`gemini-3.5-flash-lite` 免費額度、`gemini-embedding-001`）
- **流程編排 / 工具協定**：LangGraph、MCP（Python SDK，stdio）
- **向量檢索**：NumPy 實作餘弦相似度；FAQ 向量透過 `build_index.py` 預先計算存為 `.npy`，啟動時直接載入
- **資料庫**：SQLite（儲存營業時間、價格、客人、預約草稿、正式預約與對話紀錄）
- **介面與部署**：Gradio、Hugging Face Spaces；LINE Messaging API（FastAPI Webhook，本機）

## 檢索評估

以 30 題評估題測試 RAG 檢索（24 題有標準答案、6 題為範圍外問題；評估題由 AI 草擬，FAQ 與資料皆為模擬）。

| 指標 | 結果 |
| :--- | :--- |
| Top-1 命中率 | **87.5%（21 / 24）** |
| Top-3 命中率 | **100%（24 / 24）** |

<details>
<summary>點擊展開：檢索評估發現與重現方式</summary>

**評估發現**
1. **Top-1 與 Top-3 差 3 題**：這 3 題的正確 FAQ 皆在前 3 名內，未來可評估將前 3 筆一併交給 LLM 判斷。
2. **範圍外分數分佈**：範圍外題目的最高相似度為 `0.61～0.779`，低於有答案題目的最低分 `0.825`；分數較高的離題題目皆與髮廊相關（如販售商品、帶寵物入店）。
3. **門檻與拒答機制**：因兩組分數間隔僅約 `0.046` 且樣本數較少，目前未設硬性相似度門檻，而是透過 System Prompt 約束拒答；實測分數最高的 2 題離題問題皆能明確承認查不到。

**重現方式**
先執行 `eval_retrieval.py`（呼叫 Gemini Embedding 30 次，產生 `eval/eval_vectors.npy`），再執行 `eval_score.py`（僅讀取本機檔案）。

</details>

---

## 深度技術文件（點擊展開）

<details>
<summary>架構設計決策（Tool Calling / RAG / LangGraph / 預約草稿 / MCP / LINE）</summary>

### 1. 為什麼使用 Tool Calling 與 RAG，並將 RAG 包成工具？
- **Tool Calling**：僅依賴 System Prompt 回答固定資訊易產生幻覺，因此將營業時間、價格等結構化查詢封裝為工具，確保資料來源唯一。
- **RAG**：染後保養、預約規則等描述性問題無法窮舉成工具，故改採 Embedding ＋ 餘弦相似度進行語意檢索。
- **將 RAG 包成工具**：把 `retrieve` 包裝為僅暴露 `question` 參數的 `search_faq` 工具，與其他工具並列，讓 LLM 依意圖自主決定呼叫對象，無需額外撰寫規則式路由。

### 2. 為什麼用 Router 分派給不同 Agent？
問答屬於單次處理，預約則是需要追蹤狀態與分岔的多步驟流程。若混在單一 `ask` 函式中會導致 Prompt 與工具過於龐雜。透過 Router 分派後，各 Agent 專注單一職責，擴充性更高。

### 3. 為什麼用「預約草稿」記錄狀態，而不是把整段對話歷史丟給 LLM？
預約流程僅需「服務項目」與「日期」兩項資訊，因此以結構化的預約草稿儲存於 **SQLite**（以 ID 為主鍵），每輪只將「當前這句話＋草稿內容」交給 LLM：
1. **輸入長度固定**：避免 Token 消耗與延遲隨對話變長而增加。
2. **行為可預期**：由程式精確控制欄位補齊、異常清空與預約完成後的重置，且資料持久化不因程式修改或重啟遺失。
3. **容易除錯**：草稿狀態明確，可直接於介面檢視系統目前記住的資訊。

*代價*：記憶範圍僅限預約欄位，不包含一般 FAQ 問答的上下文脈絡。

### 4. 為什麼把工具搬到 MCP Server？
- **動機與做法**：將營業時間、價格查詢、FAQ 檢索移至獨立的 `mcp_server.py`，由 `app.py` 透過 MCP Client（stdio）呼叫，達成工具規範化與邏輯解耦，並移除主程式內重複的工具邏輯。
- **例外與容錯**：預約流程查營業日屬固定邏輯，不經過 LLM 判斷，故由程式直接呼叫以省去額外開銷；若 MCP 呼叫失敗，系統回覆「暫時無法查詢」而不退回本機函式，避免雙重維護。
- **代價與現況**：每次工具呼叫需啟動 Server，本機單次實測約 **2.7～4.5 秒**（同句多工具共用連線）；給 Gemini 的工具宣告目前仍為手寫，尚未改為從 Server 自動取得。

### 5. 為什麼 LINE 串接不改動 LangGraph 流程？
Gradio 網頁版透過獨立欄位取得姓名，LINE 聊天室則無此欄位。選擇在 LINE 介面層處理姓名詢問與綁定，而不修改核心預約流程，驗證了分層架構的獨立性。

</details>

<details>
<summary>LINE 串接實作細節與限制</summary>

**架構**：LINE 平台以 Webhook 將訊息送至 `line_webhook.py`（FastAPI），驗簽後交給與網頁版相同的 Router＋Agent 流程處理，再以 Reply API 回覆。目前於本機以 ngrok 通道對外，需於 `.env` 設定 `LINE_CHANNEL_SECRET` 與 `LINE_CHANNEL_ACCESS_TOKEN`。

**預約時取得姓名的設計**：
首次預約時若預約草稿的服務與日期皆已填齊，但資料庫尚無此 LINE ID 的姓名，下一句話會直接視為姓名（不經過 Router）並將「LINE ID → 姓名」存入 SQLite，後續預約不再重複詢問。

**LINE 端目前限制**：
- 目前僅限本機執行（ngrok），尚未部署至雲端，亦無隱私權說明。
- 等待姓名階段，30 字內任何文字皆會被視為姓名（尚無防呆或驗證機制，同名視為同一人）。
- 僅處理文字訊息（忽略貼圖與加好友事件）；`replyToken` 本機實測約 10 秒內可正常回覆。

</details>

<details>
<summary>目前系統限制與後續規劃</summary>

### 已知限制
- **資料與部署**：Hugging Face Space 的檔案系統為暫存性質，Space 重啟後 SQLite 內的資料會重置；多 Agent 版介面目前固定使用「一般舊客」身分。
- **檢索與生成**：無相似度硬性門檻，且 LLM 取得正確 FAQ 後偶爾仍可能補充額外建議（目前以 Prompt 約束）。
- **預約規則與記憶**：以日期為單位（不含時段、不檢查當日是否已過營業時間、替代日期最多往後找兩週）；日期解析支援「禮拜X／下禮拜X」，不含「大後天／下個月」；FAQ 問答不保留多輪追問脈絡。
- **多意圖與多服務限制**：目前單句僅能提取一項 `service` 欄位，且 Router 單次僅輸出單一意圖標籤（無法同時處理「剪髮多少錢？幫我約明天」）。
- **環境差異**：本機與 Hugging Face 的 `numpy`/`pandas` 大版本不同，評估程式僅於本機執行過。

### 後續規劃
- 將 LINE 版部署至雲端並補上隱私說明，資料庫遷移至雲端持久化服務。
- 以政府資料開放平臺的真實 FAQ 驗證 RAG 檢索品質，並測試相似度門檻與 Top-3 交由 LLM 判斷的效果。
- 擴充支援單句多項服務與多意圖分派。
- 導入 Claude API 進行對照比較，並將 Gemini 工具宣告改為從 MCP Server 自動取得。

</details>

<details>
<summary>部署紀錄：依賴版本不一致排除</summary>

- **現象**：加入 MCP 後推送至 Hugging Face 建置成功但啟動失敗，報錯 `ImportError: cannot import name 'genai' from 'google'`。
- **原因**：`requirements.txt` 未鎖定 `google-genai` 版本，HF 自動安裝最新版（2.33.0），與本機版本（2.25.0）不相容。
- **解法**：於 `requirements.txt` 鎖定 `google-genai==2.25.0` 後排除問題。

</details>

---

## 快速開始（本機）

**需求**：Python 3.11 或 3.12、[Git LFS](https://git-lfs.com)（向量檔以 LFS 儲存）、Gemini API 金鑰。

```bash
git lfs install
git clone https://github.com/jimmy40901/booking-chatbot-poc.git
cd booking-chatbot-poc
pip install -r requirements.txt gradio==6.29.1
copy .env.example .env
```

- 請務必使用 `git clone`（勿用 Download ZIP），未安裝 Git LFS 會導致 `data/faq_vectors_q.npy` 僅為指標檔而檢索失敗。
- `gradio==6.29.1` 要求 `mcp < 2.0`，故 `requirements.txt` 已鎖定 `mcp==1.30.0`。
- 於 `.env` 填入 `GEMINI_API_KEY`（必填）；`ADMIN_TOKEN` 與 LINE 變數為選填。**金鑰請勿提交至 Git。**

**啟動服務**
```bash
python app.py
```
首次啟動會自動建立 `booking.db` 並寫入模擬資料，開啟 `[http://127.0.0.1:7860](http://127.0.0.1:7860)` 即可使用（`mcp_server.py` 會於需要時自動啟動）。

- **LINE 本機啟動**：執行 `python -m uvicorn line_webhook:app --port 8000`，並將 ngrok 網址加上 `/callback` 填入 LINE Webhook。
- **更新 FAQ**：修改 `data/faq.csv` 後，請先刪除 `data/faq_vectors_q.npy` 再執行 `python build_index.py` 重建索引。
- **部署至 Hugging Face Spaces**：於 Space Settings 新增名為 `GEMINI_API_KEY` 的 Secret 即可，無需上傳 `.env`。
