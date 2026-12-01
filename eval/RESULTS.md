# Evaluation results

_Generated 2026-12-02 00:15 — regenerate with `python eval/run_eval.py`._

## A. Retrieval ablation (gold page in top-k)

| config | n | recall@1 | recall@3 | recall@5 | recall@8 | recall@20 | MRR | s/query |
|---|---|---|---|---|---|---|---|---|
| bm25-only | 13 | 0.385 | 0.769 | 0.923 | 0.923 | 0.923 | 0.599 | 0.02 |
| dense-only [bge-m3] | 13 | 0.769 | 0.846 | 0.923 | 1.000 | 1.000 | 0.825 | 1.04 |
| hybrid RRF [bge-m3] | 13 | 0.692 | 0.846 | 0.846 | 1.000 | 1.000 | 0.790 | 0.11 |
| hybrid+rerank [bge-m3] | 13 | 0.769 | 1.000 | 1.000 | 1.000 | 1.000 | 0.885 | 1.38 |
| dense-only [qwen3-0.6b] | 13 | 0.846 | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 | 0.63 |
| hybrid RRF [qwen3-0.6b] | 13 | 0.846 | 0.846 | 0.923 | 1.000 | 1.000 | 0.878 | 0.09 |
| hybrid+rerank [qwen3-0.6b] | 13 | 0.692 | 1.000 | 1.000 | 1.000 | 1.000 | 0.846 | 0.96 |

## B. End-to-end behaviour

- Answerable questions answered: **15/15**
- Mean citation precision (verified citation lands on a gold page): **0.58**
- Unanswerable questions correctly refused: **6/6**

### Answerable

| id | question | answered | citations | rejected | cite precision | expected figures | guard |
|---|---|---|---|---|---|---|---|
| A1 | What was HCLTech's revenue from operations in FY2026? | yes | 4 | 0 | 0.50 | 1/1 | extractive-fallback |
| A2 | What was Infosys's consolidated revenue from operations for the year ended March 31, 2026? | yes | 4 | 0 | 0.75 | 0/1 | extractive-fallback |
| A3 | What revenue from operations did LTIMindtree report for FY26? | yes | 4 | 0 | 0.75 | 1/1 | extractive-fallback |
| A4 | What was Wipro's consolidated revenue from operations for the year ended March 31, 2026? | yes | 4 | 0 | 0.25 | 0/1 | extractive-fallback |
| A5 | What revenue from operations did Tech Mahindra report for financial year 2025-26? | yes | 4 | 0 | 0.75 | 1/1 | extractive-fallback |
| A6 | Compare the FY2026 revenue from operations of Infosys, Wipro and HCLTech. | yes | 4 | 0 | 0.75 | 2/3 | extractive-fallback |
| A7 | What attrition rate does HCLTech report for FY2026? | yes | 4 | 0 | 0.25 | 1/1 | extractive-fallback |
| A8 | What was Tech Mahindra's voluntary attrition rate for IT employees in FY26? | yes | 4 | 0 | 0.75 | 1/1 | extractive-fallback |
| A9 | What attrition rate did LTIMindtree report in FY26 and what was it in FY25? | yes | 4 | 0 | 0.50 | 2/2 | extractive-fallback |
| A10 | How many employees did Tech Mahindra have as on March 31, 2026? | yes | 4 | 0 | 0.00 | 0/1 | extractive-fallback |
| A11 | What was HCLTech's global workforce at the end of FY26? | yes | 4 | 0 | 0.50 | 1/1 | extractive-fallback |
| A12 | Compare the attrition rates reported by HCLTech, Tech Mahindra and LTIMindtree for FY26. | yes | 4 | 0 | 0.50 | 2/3 | extractive-fallback |
| A13 | What does Wipro's annual report say about its investments in artificial intelligence? | yes | 4 | 0 | 1.00 | - | extractive-fallback |
| A14 | What principal risks does Tech Mahindra identify in its annual report? | yes | 4 | 0 | 1.00 | - | extractive-fallback |
| A15 | How does LTIMindtree describe its revenue by geography in FY26? | yes | 4 | 0 | 0.50 | 0/3 | extractive-fallback |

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

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- HCLTech (PDF p.116): "Revenue from operations in the year ended 31 March 2026 increased by 11.2% to ₹130,144 crores from ₹117,055 crores in the year ended 31 March 2025."
- HCLTech (PDF p.124): "|Revenue from operations|55,031|100.0%|51,105|100.0%|7.7%|"
- HCLTech (

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.116, printed p.113]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.124, printed p.121]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.115, printed p.112]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.225, printed p.222]`

**[A2] What was Infosys's consolidated revenue from operations for the year ended March 31, 2026?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Infosys (PDF p.333): "Revenue from operations for the year ended March 31, 2026 and March 31, 2025 is as follows:"
- Infosys (PDF p.78): "On a consolidated basis, for the year ended March 31, 2026, approximately 97.1% were export revenues whereas 2.9% were domestic 

- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.333, printed p.122]`
- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.78, printed p.109]`
- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.356, printed p.387]`
- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.334, printed p.365]`

**[A3] What revenue from operations did LTIMindtree report for FY26?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- LTIMindtree (PDF p.184): "|**Non-current assets**<br>(a)<br>Property, plant and equipment|3|19,954|19,084|Revenue from operations|26|4,04,822|366,825|"
- LTIMindtree (PDF p.100): "USD revenue for FY26 increased 6.0% to USD 4,763.8 Million, while INR revenue rose 11.

- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.184, printed p.364]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.100, printed p.196]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.8, printed p.13]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.84, printed p.164]`

**[A4] What was Wipro's consolidated revenue from operations for the year ended March 31, 2026?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Wipro (PDF p.27): "Our revenue from the IT Products segment increased by 157.80% for the year ended March 31, 2026, compared to our revenue for the year ended March 31, 2025."
- Wipro (PDF p.485): "Context: Notes to the Consolidated Financial Statements / Informatio

- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.27, printed p.50]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.485, printed p.511]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.284, printed p.4]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.361, printed p.387]`

**[A5] What revenue from operations did Tech Mahindra report for financial year 2025-26?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Tech Mahindra (PDF p.253): "For the financial year 2025-26, the Company reported Revenue from Operations of ` 568,154 Mn, representing a 7.2% growth over the previous year."
- Tech Mahindra (PDF p.253): "On a standalone basis, the Company reported Revenue from Opera

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.253, printed p.251]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.253, printed p.251]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.484, printed p.526]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.321, printed p.319]`

**[A6] Compare the FY2026 revenue from operations of Infosys, Wipro and HCLTech.**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Infosys (PDF p.333): "Revenue from operations for the year ended March 31, 2026 and March 31, 2025 is as follows:"
- HCLTech (PDF p.116): "Revenue from operations in the year ended 31 March 2026 increased by 11.2% to ₹130,144 crores from ₹117,055 crores in the year 

- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.333, printed p.122]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.116, printed p.113]`
- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.254, printed p.285]`
- `[Infosys | Infosys Integrated Annual Report 2025-26 | PDF p.287, printed p.459]`

**[A7] What attrition rate does HCLTech report for FY2026?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- HCLTech (PDF p.135): "As of March 31, 2026, HCLTech’s global workforce stood at 2,27,181, supported by sustained engagement actions and an LTM attrition rate of 12.5%."
- HCLTech (PDF p.98): "**95 HCLTech** Integrated Annual Report 2025-26"
- HCLTech (PDF p.118): "*

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.135, printed p.132]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.98, printed p.95]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.118, printed p.115]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.83, printed p.80]`

**[A8] What was Tech Mahindra's voluntary attrition rate for IT employees in FY26?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Tech Mahindra (PDF p.235): "• 12.1% voluntary attrition rate for IT employees, in FY26"
- Tech Mahindra (PDF p.122): "**40%* 12.1% LTM** Open positions filled by Voluntary attrition rate for IT internal candidates in FY26 employees during FY26"
- Tech Mahindra (PDF 

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.235, printed p.233]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.122, printed p.120]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.303, printed p.301]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.25, printed p.23]`

**[A9] What attrition rate did LTIMindtree report in FY26 and what was it in FY25?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- LTIMindtree (PDF p.11): "13.3% Attrition rate (down from 14.4% in FY25)"
- LTIMindtree (PDF p.101): "- → Effective tax rate was at 26.6% in FY26, compared to 25.9% in FY25"
- LTIMindtree (PDF p.9): "Attrition rate dropped to 13.3% (FY25: 14.4%), reflecting improved 

- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.11, printed p.18]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.101, printed p.198]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.9, printed p.14]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.8, printed p.13]`

**[A10] How many employees did Tech Mahindra have as on March 31, 2026?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Tech Mahindra (PDF p.592): "||**March 31, 2026**|**March 31, 2025**|"
- Tech Mahindra (PDF p.405): "|**March 31, 2026**|**Headcount**|**Median**|**Headcount**|**Median**|**Headcount**|**Median**|"
- Tech Mahindra (PDF p.139): "||**Leave in FY24 as**|**March 31, 2026

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.592, printed p.590]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.405, printed p.403]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.139, printed p.137]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.303, printed p.301]`

**[A11] What was HCLTech's global workforce at the end of FY26?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- HCLTech (PDF p.13): "Total People Count Freshers added<br>FY26 227,181 11,744<br>FY25 223,420 7,829<br>FY24 227,481 12,141<br>FY23 225,944 26,734<br>FY22 208,877 23,000<br>29.6%<br>Women in workforce<br>31%<br>Gen Z employees<br><!-- End of picture text -->"
- HCLTe

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.13, printed p.10]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.13, printed p.10]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.225, printed p.222]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.223, printed p.220]`

**[A12] Compare the attrition rates reported by HCLTech, Tech Mahindra and LTIMindtree for FY26.**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- HCLTech (PDF p.83): "HCLTech reported a consolidated revenue of ₹130,144 crores in FY26, supported by a growing AI portfolio, AI service transformation and acceleration in growth markets."
- HCLTech (PDF p.225): "|3|People<br>- Talent,<br>Inclusion and<br>Well-being

- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.83, printed p.80]`
- `[HCLTech | HCLTech Integrated Annual Report 2025-26 | PDF p.225, printed p.222]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.235, printed p.233]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.9, printed p.14]`

**[A13] What does Wipro's annual report say about its investments in artificial intelligence?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Wipro (PDF p.185): "Wipro Limited (“ **Wipro** ” or “ **the Company** ” or “ **we** ” or “ **our** ” or “ **us** ”), is a leading artificial intelligence (“ **AI** ”) powered technology services and consulting company focused on building innovative solutions that ad

- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.185, printed p.211]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.403, printed p.429]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.29, printed p.54]`
- `[Wipro | Wipro Integrated Annual Report 2025-26 | PDF p.11, printed p.19]`

**[A14] What principal risks does Tech Mahindra identify in its annual report?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- Tech Mahindra (PDF p.264): "The elements of risk as identified by the Company with the impact and mitigation strategy are detailed in the Enterprise Risk section of the Integrated Annual Report and also in the Management Discussion and Analysis Report."
- Tech Mahin

- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.264, printed p.262]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.108, printed p.106]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.60, printed p.58]`
- `[Tech Mahindra | Tech Mahindra Integrated Annual Report FY2025-26 | PDF p.59, printed p.57]`

**[A15] How does LTIMindtree describe its revenue by geography in FY26?**

> Extractive answer — no language model was available, so these passages are quoted verbatim from the reports rather than summarised:
- LTIMindtree (PDF p.100): "USD revenue for FY26 increased 6.0% to USD 4,763.8 Million, while INR revenue rose 11.3% to INR 423,076 Million."
- LTIMindtree (PDF p.8): "Revenue for FY26 stood at USD 4.8 Billion (FY25: USD 4.5 Billion), reflecting a growth of 5.3% in co

- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.100, printed p.196]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.8, printed p.13]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.84, printed p.164]`
- `[LTIMindtree | LTIMindtree Integrated Annual Report 2025-26 | PDF p.23, printed p.42]`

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

