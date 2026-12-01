# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Than Duc Trung · **MSSV:** 2A202603449 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4.1`, `MODEL_FAST=gpt-4.1-mini`, `EMBED_MODEL=text-embedding-3-small` (BM25 + embedding, fuse bằng RRF). Giá dùng để tính cost: strong 2 / 8, fast 0.40 / 1.60 USD cho 1M token vào / ra (giá niêm yết thật của OpenAI, không phải placeholder).

## 0. Đọc repo

1. **Công bằng.** Mọi hệ thống đi qua cùng một `llm.chat()` (cùng client, model, `max_tokens`), và trừ `closed_book`, đều sinh câu trả lời bằng `flat_rag.generate()` với cùng `ANSWER_SYSTEM`. Vì vậy chỉ có *context* là khác nhau. Token được đếm theo từng thread (`threading.local`). Trong `llm.imap()`, mỗi worker reset bộ đếm của nó, rồi `_merge` cộng vào `Usage` của thread cha (có khoá `_lock`). Cache hit vẫn cộng token và latency gốc (`sec`), nên chạy lại thì số liệu không đổi.
2. **Metadata một trang:** `url, title, section, prev, next, links, symbols` (cộng thêm `slug`, `markdown` khi đọc). `links` và `next` dùng cho tool `follow_links` (Part 3) và cạnh `LINKS_TO`/`NEXT` (Part 5). `symbols` dùng cho cạnh `MENTIONS`/`MEMBER_OF` và làm seed của GraphRAG. `section` dùng cho cạnh `IN_SECTION`, và near-duplicate (Part 4b) chỉ so các cặp khác section.
3. **25 câu:** 13 single_hop, 4 multi_hop, 3 cross_component, 2 aggregation, 2 unanswerable (q24, q25), 1 conflict (q11). *Dự đoán trước khi chạy:* flat sẽ thua ở conflict (chỉ lấy một phía), multi_hop và cross_component (thiếu trang thứ hai), aggregation (thông tin rải rác). Đối chiếu ở mục 7: dự đoán chỉ đúng với **conflict**.

## 1. Khám phá corpus

| Section | Số trang | Section | Số trang |
|---|---|---|---|
| timeline-js | 24 | basics | 8 |
| timeline-react | 21 | best-practices | 7 |
| examples | 13 | integrations | 6 |
| features | 12 | about | 5 |
| installing | 10 | graph-nexus / site | 3 / 1 |

- **Độ dài:** dài nhất là `graph-nexus-timeline-js-api` (41 246 ký tự), sau đó `timeline-react-api` (34 757) và `graph-nexus-api` (19 027). Ngắn nhất là `examples-teammessages` (105 ký tự). Tổng cộng 443 612 ký tự.
- **Gần trùng:** có 17 cặp đạt Jaccard ≥ 0.5 (shingle 5 từ), trong đó 16 cặp khác section. Cả 16 cặp đều là `timeline-react-*` ↔ `timeline-js-*` (handling-time, heatmap, api…).
- **Symbol:** chỉ 34/110 trang có symbol (266 symbol khác nhau). Top 15: `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8), `Chart.options`, `Chart.expand`, `Chart.setProperties`, `Chart.merge`, `Graph.neighbours` (mỗi cái 6), `Chart.serialize`, `Chart.filter`, `GraphNexus.create`, `Chart.export`, `Chart.show`, `Chart.getItem`, `TimeBarEvents` (mỗi cái 5).

**Nhận xét.**
- Gần 40% corpus (45/110 trang) là hai bản Timeline gần như giống hệt nhau. Top-k vì thế dễ bị lấp bằng hai bản sao của cùng một đoạn.
- Thông tin rải trên nhiều trang. Ví dụ, chuyện PDF export có cần thư viện ngoài hay không được nhắc ở 3 trang và chúng mâu thuẫn nhau (12 trang có chữ "pdf").
- Ba trang API dài từ 19 đến 41 nghìn ký tự, nên chunk cố định cắt ngang các mục.

## 2. Chunking, BM25, flat RAG

Đo `get_retriever(strategy).search(q, 6)` trên **23 câu có gold** (q24, q25 không có gold). Cột "BM25" là khi tắt embedding.

| Câu hỏi | Gold page | `fixed` top-6 | `heading` top-6 | BM25 `fixed` / `heading` |
|---|---|---|---|---|
| q09 combos → map mode | map-mode, combos | 2/2 | 2/2 | 1/2 / 1/2 |
| q10 3D + map mode | 3d-view, map-mode | 2/2 | **1/2** | 1/2 / 1/2 |
| q11 PDF third-party | pdf-export, security, third-party | 3/3 | 3/3 | **2/3** / 3/3 |
| q18 deprecated API | deprecation-process, upgrading | 2/2 | **1/2** | 1/2 / 1/2 |
| q23 combos + performance | performance, combos, layout-basics | 3/3 | **2/3** | 3/3 / 3/3 |
| 18 câu còn lại | — | đủ | đủ | đủ |
| **Recall@6 trung bình** | | **1.000** | 0.942 | 0.920 / **0.935** |

Khi chỉ dùng BM25, `heading` tốt hơn `fixed` (0.935 so với 0.920; ví dụ q11 được 3/3 so với 2/3). Khi bật embedding thì ngược lại, `fixed` đạt 23/23.

Giải thích:
- **Với `fixed`:** chunk 1 200 ký tự to hơn chunk heading (trung vị 386 ký tự). Embedding của chunk lớn chứa nhiều ngữ cảnh hơn, và 6 chunk lớn phủ được nhiều trang hơn.
- **Với `heading`:** cả 3 câu bị trượt (q10, q18, q23) đều là multi_hop hoặc cross_component. Ở các câu này, 6 slot bị chiếm bởi nhiều section của *cùng* một trang. Ví dụ q10 lấy nhiều mục của `3d-view` mà bỏ lỡ `map-mode`.
- **Breadcrumb** (`PDF Export > Dependencies`) thêm từ khoá của tiêu đề vào mọi chunk. Một đoạn như "None. The PDF writer is built in…" vốn không có chữ "PDF export". Nhờ breadcrumb, đoạn đó vẫn khớp với câu hỏi và vẫn hiểu được khi tách khỏi trang.
- **Tokenizer** tách `GraphNexus.webGLSupport()` thành `graphnexus.webglsupport, graphnexus, webglsupport, graph, nexus, web, gl, support`. Nhờ đó câu hỏi "check WebGL support" (q01) khớp được tên API. Câu này đứng hạng 1 với cả hai chiến lược.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (dừng ngay bước 1) | 1 | `answer()` | judge thấy đủ (sufficient=True) |
| q14 (phải đọc thêm trang) | 3 | `search("Timeline 2.0 migration differences React vs p…")` +1 → `open_page(graph-nexus-timeline-react-migration)` +1 → `answer()` | đủ sau khi mở trang React migration |
| q25 (unanswerable) | 2 | `search("install nexus svelte")` +1 → `search("install nexus svelte")` +0 | **kẹt**: lặp lại đúng query cũ, không thêm gì mới. sufficient=False, rồi generator trả lời "does not cover" |

- **Không câu nào dùng `follow_links`** trong 25 câu. Câu duy nhất cần trang thứ hai (q14) được giải bằng `open_page`, vì slug đã có sẵn trong evidence.
- 21/25 câu dừng ngay ở bước 1. q11, q24, q25 dừng vì kẹt. Ở q11 judge cũng lặp gần như cùng một query (`…library` rồi `…libraries`). Lời nhắc "không lặp lại" trong prompt chưa đủ để ngăn việc này.
- **Chi phí so với flat:** 55 so với 25 lời gọi LLM (2.2 so với 1.0 mỗi câu). Token vào trung bình 1 741 so với 960 (+81%). Latency 3.0 s so với 2.2 s.
- Dù vậy, **cost/q gần như bằng nhau** ($0.00244 so với $0.00245). Lý do là các lời gọi judge chạy trên `gpt-4.1-mini` (rẻ hơn 5 lần), và context đưa vào generator nhỏ hơn (628 so với 902 token, vì `tool_search` lấy k=4 còn flat lấy k=6).

## 4. Compiled wiki

- **Dòng `CONFLICT:`** (trong `data/wiki/export.md`, chép nguyên văn): `CONFLICT: "PDF export requires no additional dependencies since the PDF writer is built into Nexus." [graph-nexus-features-pdf-export] vs "PDF export uses PDFKit and can also use SVG-to-PDFKit." [graph-nexus-integrations-third-party-libraries]`
- **Kiểm chứng trên `data/raw/`:**
  - `graph-nexus-features-pdf-export.md:20` ghi: *"None. The PDF writer is built into Nexus, so there is nothing extra to install…"*
  - `graph-nexus-integrations-third-party-libraries.md:25` ghi: *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*
  - `graph-nexus-about-security.md:27` ghi: *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit…"*
  - Kết luận: mâu thuẫn là có thật, giữa 1 trang và 2 trang khác.
- **Lỗi khi tổng hợp:** cũng trong `export.md`, wiki gộp sai thành *"PDFKit is built-in for PDF export"* và gán cho cả hai slug. Câu này không có trên trang gốc nào. Nghĩa là bước compile có thể bịa ra một câu "hoà giải" hai nguồn.
- `_lint.md` có 9 dòng. Một số dòng là dương tính giả, chẳng hạn "None of the facts found disagree or conflict" bị bắt vì chứa chữ "conflict". Ngoài PDF, wiki còn tìm ra mâu thuẫn Leaflet (`site` nói có sẵn, `about-security` nói phải import) và mâu thuẫn obfuscation (best-practices và timeline-js).
- **Chi phí index wiki:** 127 lời gọi (105 fast + 22 strong), 210 972 token vào / 52 135 token ra, 607.8 s LLM, **$0.47**. Số này thiếu 5 lời gọi enrich của bản smoke `--limit 5` (khoảng $0.003), vì kết quả của chúng đã có trong `out/page_notes.json`. Kết quả: 22 bài theo topic, 16 trang near-duplicate.

## 5. Knowledge graph

| Loại node | Số | Quan hệ (lớp) | Số |
|---|---|---|---|
| Symbol | 266 | MENTIONS / LINKS_TO / MEMBER_OF / IN_SECTION / NEXT (deterministic) | 434 / 347 / 256 / 110 / 95 = **1 242** |
| Value / Option / Feature | 210 / 191 / 187 | CONFIGURED_BY / REQUIRES / PART_OF / DEFAULT_IS (llm) | 299 / 285 / 282 / 125 |
| Page / Component / Method | 110 / 88 / 71 | ALTERNATIVE_TO / INCOMPATIBLE_WITH / REPLACED_BY / IGNORES (llm) | 70 / 59 / 20 / 9 → tổng llm **1 149** |
| Library / Event / Mode | 59 / 39 / 24 | MENTIONED_IN / RELATED (derived) | 1 442 / 920 = **2 362** |
| Section / Object | 11 / 11 | **Tổng** | **1 267 node, 4 753 cạnh** |

- **Tỉ lệ triple bị loại:** LLM trả về 1 191 triple, giữ lại 1 149. Sai ontology chiếm **2.6%** (31 triple, như `REMOVED` ×12, `FEATURE` ×6, `RETURNS` ×3, `EMITS` ×3…). Sai evidence chiếm **0.9%** (11 triple). Số này đo lại bằng cách phát lại 110 lời gọi từ cache, không tốn thêm tiền.
- Trong 1 149 triple được giữ, 267 triple (23%) qua kiểm tra *chỉ nhờ* ngưỡng trùng 70% số từ. Evidence của chúng không phải chuỗi con của trang (bị rút gọn bằng `...`, hoặc ghép từ nhiều chỗ).
- **3 triple hữu ích:**
  - `3D view -[INCOMPATIBLE_WITH]-> map mode [graph-nexus-features-3d-view]`: trả lời q10 trực tiếp.
  - `PDF export -[REQUIRES]-> PDFKit [graph-nexus-about-security]`: cho q11.
  - `map mode -[REQUIRES]-> Leaflet [graph-nexus-about-security]`.
- **2 triple sai nhưng lọt lưới:**
  - `map mode -[PART_OF]-> Aggregating links by icon` với evidence *"Merge the parallel links to see each route at a glance."* (trang `examples-aggregatedlinks`). Evidence này là chuỗi con đúng của trang, nên qua kiểm tra. Nhưng câu đó không hề nhắc "map mode". `evidence_ok` chỉ kiểm tra *trích dẫn có tồn tại*, không kiểm tra trích dẫn *có ủng hộ* head, relation và tail.
  - `Nexus -[INCOMPATIBLE_WITH]-> third party libraries` với evidence *"Nexus doesn't ... depend on any third party libraries"*. Evidence đúng là có, nhưng relation đã bị hiểu sai nghĩa.

## 6. GraphRAG

- **Seed của q11:**
  - Thực thể: `ent:pdf export`, `ent:require`, `ent:nexus`. Hai seed sau là nhiễu: từ "require" trong câu hỏi khớp nguyên từ với một thực thể chung chung.
  - Trang từ BM25: `third-party-libraries`, `about-security`, `pdf-export`.
- **Subgraph q11:** 251 node, 534 cạnh, 46 trang. Cả 3 gold page đều có mặt. Passages của graph gồm `basics-architecture, features-pdf-export, about-security, using-with-webpack, and-typescript, third-party-libraries`.
- **So với top-6 của flat:** `third-party-libraries, about-security, pdf-export, basics-architecture, pdf-export (chunk thứ 2), obfuscation-requirements`. Hai bên chung 4 trang, và cả hai đều có đủ 3 trang gold.
- **Vì sao graph vẫn chọn một phía:** graph trả lời *"Yes, requires PDFKit"* (0.5 điểm), còn flat trả lời *"No, built in"* (0.5 điểm).
  - Phần facts có 4 dòng `PDF export -[REQUIRES]-> PDFKit/SVG-to-PDFKit`.
  - Phía "None. The PDF writer is built in" là một *sự vắng mặt* của quan hệ. Ontology không biểu diễn được điều này, nên không thành triple nào.
  - Kết quả là graph thiên về phía có thể viết thành cạnh.
- **Bỏ hub cut-off** (đặt `HUB_DEGREE = 10**9` trong script nháp, không commit):
  - Graph có 54 node có degree > 40 (`page:graph-nexus-api-signatures` 210, `page:graph-nexus-api` 143, `ent:timeline` 115…).
  - q11: subgraph tăng từ 251 lên **510 node** và từ 534 lên **1 543 cạnh**. q10 lên 772 node.
  - Câu trả lời q11 **không đổi**: cùng 6 passage, khoảng 2 665 token context. Lý do là `_edge_score` + `MAX_FACTS=40` đã cắt bớt nhiễu.
  - Vậy hub cut-off chủ yếu giảm chi phí duyệt đồ thị. Trên câu này nó không ảnh hưởng đến độ chính xác.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 34% | 0% | 2.03 | 1.0 | 52 / 69 | 0.0007 | 0 |
| flat | **98%** | 94% | 2.20 | 1.0 | 960 / 66 | 0.0024 | 0 |
| agentic | 94% | 94% | 3.00 | 2.2 | 1741 / 112 | 0.0024 | 0 |
| wiki | 80% | 96% | **1.38** | 1.0 | 1860 / 64 | 0.0042 | 0 |
| graph | 84% | 80% | 1.65 | 1.0 | 2531 / 58 | 0.0055 | 0 |
| hybrid | 90% | **98%** | 1.65 | 1.0 | 2651 / 61 | 0.0058 | 0 |

1. **Thắng theo loại câu.**
   - flat cao nhất hoặc bằng cao nhất ở mọi loại trừ **conflict**: single_hop 100%, multi_hop 100%, cross_component 100%, aggregation 100%, unanswerable 100%.
   - **wiki là hệ thống duy nhất đúng q11** (100% so với 50% của mọi hệ thống khác), vì bước compile đặt facts của nhiều trang cạnh nhau và ghi `CONFLICT`. Câu trả lời wiki: *"There is a conflict in the documentation…"*.
   - graph và hybrid hoà flat ở multi_hop (q06, q17, q18, q23) nhưng thua ở q14. Seed của q14 toàn thực thể chung chung (`ent:javascript`, `ent:component`, `ent:migration`, `ent:timeline`, `ent:react`), passages kéo về `examples`, `react-getting-started`…, và generator trả lời "does not cover".
   - Trên nhóm multi_hop + cross_component + conflict (n=8): flat 93.8%, hybrid 81.3%. **Không đạt bonus** "graph hơn flat ≥ 15 điểm %".
2. **Recall và accuracy.** Recall không giải thích được accuracy. Có 15 trường hợp recall = 100% mà vẫn bị trừ điểm.
   - wiki có recall 96% (cao thứ hai) nhưng accuracy thấp nhất trong các hệ thống RAG (80%). Ở q03, q10, q15, q21 nó trả lời "does not cover" dù trang gốc được trích nguồn. Ví dụ q10: bài `wiki/3d-view.md` không còn câu nào về map mode. Bước enrich chỉ giữ ≤ 10 fact mỗi trang, nên chi tiết bị mất trước khi tới generator.
   - hybrid ở q14 có recall 100% nhưng 0 điểm: chunk đúng nằm cuối một context dài hơn 2 600 token toàn nhiễu.
   - Chiều ngược lại: flat q10 và q18 chỉ có recall 50% mà vẫn đúng 100%, vì một trang đã đủ để trả lời.
3. **Điểm hoà vốn.** Công thức: chi phí index ÷ (cost/q của flat − cost/q của hệ thống).
   - wiki: $0.47 ÷ ($0.00245 − $0.00423) = $0.47 ÷ (−$0.00178).
   - graph: $0.883 ÷ ($0.00245 − $0.00553) = $0.883 ÷ (−$0.00308).
   - Mẫu số âm, vì context wiki/graph *dài hơn* context flat. Vậy **không bao giờ hoà vốn về chi phí**, và trên corpus này cũng không bù lại bằng accuracy (flat có accuracy cao hơn).
   - Wiki chỉ đáng giá cho loại câu conflict. Lợi thế còn lại của nó là latency thấp hơn (1.38 s so với 2.20 s).
4. **Kiểm tra tay 5 câu.** Đồng ý với judge **4/5**.

   | Câu / hệ thống | Judge | Tôi chấm | Lý do |
   |---|---|---|---|
   | q03 graph | 0.5 | 0.5 | Thiếu ý "force-directed" |
   | q07 hybrid | 0.5 | 0.5 | Thiếu betweenness và eigencentrality |
   | q11 flat | 0.5 | 0.5 | Chọn một phía |
   | q14 hybrid | 0 | 0 | Abstain sai |
   | q07 wiki | **1.0** | **0.5** | Câu trả lời thêm ý "Degree, Closeness… take link direction into account". Trang `graph-centrality` ghi Degree và Closeness dùng `direction:'any'`, nên đây là một khẳng định sai thêm vào. |

   Các thiên lệch có thể có:
   - **Self-preference:** judge dùng cùng `gpt-4.1` với generator.
   - **Độ dài:** judge dễ dãi với câu trả lời dài liệt kê nhiều ý (q07 wiki).
   - Câu unanswerable được 1 điểm qua shortcut `ABSTAIN` mà không cần gọi LLM.

**Độ tin cậy thống kê.** Bootstrap 1 000 lần, lấy mẫu lại 25 câu:
- flat − wiki = +0.18, 95% CI [+0.02, +0.34]
- flat − graph = +0.14, CI [+0.02, +0.28]
- flat − hybrid = +0.08, CI [0.00, +0.18]
- flat − agentic = +0.04, CI [0.00, +0.12]

Chỉ hai khoảng cách flat > wiki và flat > graph có CI không chứa 0.

**Giới hạn:**
- Chỉ 25 câu, và conflict chỉ có n=1, aggregation n=2.
- Mỗi hệ thống chạy một lần, không lấy nhiều mẫu. Model 4.1 không đặt temperature = 0, và cache giữ nguyên lần sinh đầu tiên.
- Judge cùng model với generator.
- Corpus nhỏ (110 trang, khoảng 444 nghìn ký tự), nên flat với k=6 gần như luôn lấy đủ trang.
- Embedding được bật cho flat và agentic, nhưng retriever của wiki chỉ dùng BM25.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (heading chunks + BM25 + embedding)** làm hệ thống chính, và thêm **bước compile wiki chạy định kỳ chỉ để lint mâu thuẫn**."*

- Trên corpus này, flat đạt 98% với $0.0024 mỗi câu và một lời gọi LLM.
- Wiki và graph tốn thêm $0.47 và $0.88 tiền index, cost/q cao hơn, và kém flat có ý nghĩa thống kê (+0.18 và +0.14, CI không chứa 0).
- Giá trị thật sự của wiki là phát hiện tài liệu tự mâu thuẫn (q11, cùng các mâu thuẫn Leaflet và obfuscation trong `_lint.md`). Đó là thông tin cho người viết docs sửa, hơn là cho người hỏi.
- Nếu corpus lớn gấp nhiều lần, hoặc câu hỏi multi-hop thật sự cần nối trên 2 trang, tôi sẽ đo lại hybrid. Trước đó cần sửa hai lỗi đã thấy: seed bằng thực thể chung chung (q14) và evidence không kiểm tra head/tail.
