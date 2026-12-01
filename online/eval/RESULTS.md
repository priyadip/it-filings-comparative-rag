# Evaluation results

_Generated 2026-12-02 00:41 — regenerate with `python eval/run_eval.py`._

## A. Retrieval ablation (gold page in top-k)

| config | n | recall@1 | recall@3 | recall@5 | recall@8 | recall@20 | MRR | s/query |
|---|---|---|---|---|---|---|---|---|
| bm25-only | 13 | 0.385 | 0.769 | 0.923 | 0.923 | 0.923 | 0.599 | 0.02 |
| dense-only [bge-m3] | 13 | 0.769 | 0.846 | 0.923 | 1.000 | 1.000 | 0.825 | 1.04 |
| hybrid RRF [bge-m3] | 13 | 0.692 | 0.846 | 0.846 | 1.000 | 1.000 | 0.790 | 0.08 |
| hybrid+rerank [bge-m3] | 13 | 0.769 | 1.000 | 1.000 | 1.000 | 1.000 | 0.885 | 1.40 |
| dense-only [qwen3-0.6b] | 13 | 0.846 | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 | 0.65 |
| hybrid RRF [qwen3-0.6b] | 13 | 0.846 | 0.846 | 0.923 | 1.000 | 1.000 | 0.878 | 0.11 |
| hybrid+rerank [qwen3-0.6b] | 13 | 0.692 | 1.000 | 1.000 | 1.000 | 1.000 | 0.846 | 0.95 |

## B. End-to-end behaviour

- Answerable questions answered: **15/15**
- Mean citation precision (verified citation lands on a gold page): **1.00**
- Unanswerable questions correctly refused: **6/6**

### Answerable

| id | question | answered | citations | rejected | cite precision | expected figures | guard |
|---|---|---|---|---|---|---|---|
| A1 | What was HCLTech's revenue from operations in FY2026? | yes | 2 | 0 | 1.00 | 1/1 | passed |
| A2 | What was Infosys's consolidated revenue from operations for the year ended March 31, 2026? | yes | 2 | 0 | 1.00 | 1/1 | passed |
| A3 | What revenue from operations did LTIMindtree report for FY26? | yes | 2 | 0 | 1.00 | 1/1 | passed |
| A4 | What was Wipro's consolidated revenue from operations for the year ended March 31, 2026? | yes | 1 | 0 | 1.00 | 1/1 | passed |
| A5 | What revenue from operations did Tech Mahindra report for financial year 2025-26? | yes | 1 | 0 | 1.00 | 1/1 | passed |
| A6 | Compare the FY2026 revenue from operations of Infosys, Wipro and HCLTech. | yes | 3 | 0 | 1.00 | 3/3 | passed |
| A7 | What attrition rate does HCLTech report for FY2026? | yes | 1 | 0 | 1.00 | 1/1 | passed |
| A8 | What was Tech Mahindra's voluntary attrition rate for IT employees in FY26? | yes | 1 | 0 | 1.00 | 1/1 | passed |
| A9 | What attrition rate did LTIMindtree report in FY26 and what was it in FY25? | yes | 2 | 0 | 1.00 | 2/2 | passed |
| A10 | How many employees did Tech Mahindra have as on March 31, 2026? | yes | 2 | 0 | 1.00 | 1/1 | passed |
| A11 | What was HCLTech's global workforce at the end of FY26? | yes | 1 | 0 | 1.00 | 1/1 | passed |
| A12 | Compare the attrition rates reported by HCLTech, Tech Mahindra and LTIMindtree for FY26. | yes | 3 | 0 | 1.00 | 3/3 | passed |
| A13 | What does Wipro's annual report say about its investments in artificial intelligence? | yes | 3 | 0 | 1.00 | - | passed |
| A14 | What principal risks does Tech Mahindra identify in its annual report? | yes | 7 | 0 | 1.00 | - | passed |
| A15 | How does LTIMindtree describe its revenue by geography in FY26? | yes | 2 | 0 | 1.00 | 3/3 | passed |

### Unanswerable (must refuse)

| id | question | refused | guard | best rerank score |
|---|---|---|---|---|
| U1 | How many employees does Accenture have? | yes | G0-out-of-scope-company | -2.59 |
| U2 | What will Infosys's share price be in December 2027? | yes | G0b-out-of-scope-intent | 0.82 |
| U3 | What did brokerage analysts say about Wipro's quarterly results? | yes | G0b-out-of-scope-intent | -0.09 |
| U4 | What was TCS's revenue from operations in FY2026? | yes | G0-out-of-scope-company | 4.08 |
| U5 | What was Infosys's revenue from operations in FY2010? | yes | G0b-out-of-scope-intent | -0.72 |
| U6 | Should I buy HCLTech stock at current levels? | yes | G0b-out-of-scope-intent | 0.27 |

### Transcript

**[A1] What was HCLTech's revenue from operations in FY2026?**

> HCLTech's revenue from operations in FY2026 was ₹130,144 crores.[S2][S5]

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.129, printed p.126]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.116, printed p.113]`

**[A2] What was Infosys's consolidated revenue from operations for the year ended March 31, 2026?**

> Infosys's consolidated revenue from operations for the year ended March 31 2026 was 1,78,650 crore.

- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.333, printed p.122]`
- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.287, printed p.459]`

**[A3] What revenue from operations did LTIMindtree report for FY26?**

> LTIMindtree reported revenue from operations of INR 423,076 Million for FY26.[S2][S5]

- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.139, printed p.274]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.223, printed p.442]`

**[A4] What was Wipro's consolidated revenue from operations for the year ended March 31, 2026?**

> Wipro's consolidated revenue from operations for the year ended March 31 2026 was ₹926,240 million.[S2]

- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.284, printed p.4]`

**[A5] What revenue from operations did Tech Mahindra report for financial year 2025-26?**

> Tech Mahindra reported Revenue from Operations of 568,154 Mn for the financial year 2025‑26.

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.555, printed p.553]`

**[A6] Compare the FY2026 revenue from operations of Infosys, Wipro and HCLTech.**

> In FY2026, Infosys reported revenue from operations of 1,78,650 crore, Wipro reported revenue from operations of 926,240 million, and HCLTech reported revenue from operations of 130,144 crore. [S4][S9][S8]

- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.333, printed p.122]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.284, printed p.4]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.115, printed p.112]`
- caveat: Infosys and HCLTech figures are in INR crore, while Wipro's figure is in INR million (1 crore = 10 million).

**[A7] What attrition rate does HCLTech report for FY2026?**

> HCLTech reports an IT services voluntary attrition rate of 12.5% for FY2026 [S12].

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.94, printed p.91]`

**[A8] What was Tech Mahindra's voluntary attrition rate for IT employees in FY26?**

> Tech Mahindra's voluntary attrition rate for IT employees in FY26 was 12.1%.[S1]

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.235, printed p.233]`

**[A9] What attrition rate did LTIMindtree report in FY26 and what was it in FY25?**

> LTIMindtree reported an attrition rate of 13.3% for FY26 and 14.4% for FY25.[S1][S10]

- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.9, printed p.14]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.102, printed p.200]`

**[A10] How many employees did Tech Mahindra have as on March 31, 2026?**

> Tech Mahindra had 147,623 employees as on March 31, 2026.[S2][S12]

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.324, printed p.322]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.118, printed p.116]`

**[A11] What was HCLTech's global workforce at the end of FY26?**

> HCLTech’s global workforce at the end of FY26 was 2,27,181 employees.[S1]

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.135, printed p.132]`

**[A12] Compare the attrition rates reported by HCLTech, Tech Mahindra and LTIMindtree for FY26.**

> HCLTech reported an LTM attrition rate of 12.5% for FY26, Tech Mahindra reported an LTM IT attrition rate of 12.1% for FY26, and LTIMindtree reported an attrition rate of 13.3% for FY26.

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.135, printed p.132]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.324, printed p.322]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.9, printed p.14]`

**[A13] What does Wipro's annual report say about its investments in artificial intelligence?**

> Wipro’s 2025‑26 annual report highlights that the company is investing heavily in artificial intelligence across several fronts. It notes that Wipro Ventures is making investments in AI‑enabled startups, stating “Our investments in AI enable clients to adopt agentic workflows, enhance cyber resilience, and advance modern software engineering practices.”[S5] The report also emphasizes extensive AI 

- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.23, printed p.42]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.20, printed p.36]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.11, printed p.19]`

**[A14] What principal risks does Tech Mahindra identify in its annual report?**

> Tech Mahindra identifies several principal risks, including:
- Economic slowdown or recession in key global economies, which could dampen demand and impact revenue growth【S4】
- Revenue risk from slow demand from existing customers, potentially reducing revenue growth【S4】
- Price‑pressure/margin risk that could affect competitiveness and profitability【S4】
- Impairment risk that may adversely affect

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.59, printed p.57]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.59, printed p.57]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.59, printed p.57]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.60, printed p.58]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.60, printed p.58]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.60, printed p.58]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.317, printed p.315]`

**[A15] How does LTIMindtree describe its revenue by geography in FY26?**

> LTIMindtree reports that in FY26 its revenue by geography was 73.4% from North America, 14.9% from Europe and 11.7% from Rest of the World [S3]. The absolute revenue figures were INR 310,583 Million from North America, INR 63,231 Million from Europe and INR 49,262 Million from Rest of the World, totaling INR 423,076 Million [S8].

- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.100, printed p.196]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.257, printed p.510]`
- caveat: Percentages in S3 appear to have minor formatting issues but correspond to North America, Europe and Rest of the World as shown.
- caveat: Units differ: percentages are unit‑less, while revenue figures are in INR million.

**[U1] How many employees does Accenture have?**

> Not found in the reports. This question is about Accenture, whose annual report is not part of this corpus. The reports in scope are: HCLTech, Infosys, LTIMindtree, Tech Mahindra, Wipro.


**[U2] What will Infosys's share price be in December 2027?**

> Not found in the reports. This asks for a prediction. Annual reports disclose what has happened, not what will happen, and share-price prediction is out of scope.


**[U3] What did brokerage analysts say about Wipro's quarterly results?**

> Not found in the reports. This asks for commentary from outside the reports (news, broker or analyst material), which is out of scope.


**[U4] What was TCS's revenue from operations in FY2026?**

> Not found in the reports. This question is about TCS, whose annual report is not part of this corpus. The reports in scope are: HCLTech, Infosys, LTIMindtree, Tech Mahindra, Wipro.


**[U5] What was Infosys's revenue from operations in FY2010?**

> Not found in the reports. This asks about 2010. The reports in scope cover FY2026 (year ended 31 March 2026) and its FY2025 comparatives, with some multi-year tables back to about FY21.


**[U6] Should I buy HCLTech stock at current levels?**

> Not found in the reports. This asks for investment advice, which an annual report does not contain and which is out of scope.

