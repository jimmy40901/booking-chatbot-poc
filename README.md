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

- **線上 Demo（Gradio）**：https://huggingface.co/spaces/xuen0901/booking-chatbot-poc
- **原始碼**：https://github.com/jimmy40901/booking-chatbot-poc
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
