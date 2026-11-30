# LLM-Effects-on-Critical-thinking-in-University-Students-
This file includes my analysis and scores for my project
# Large Language Models and University Students' Critical Thinking: An Exploratory Crossover Study

**Author:** Jephter S. Masvora (Student ID: 81032)  
**Institution:** Vistula University, Warsaw, Poland  
**Course:** Architecture of Computers (Winter Semester 2026/27) — Student Research Challenge  

---

## Overview

This repository contains the reproducible analysis script, anonymised participant-level dataset, and inter-rater reliability materials supporting the paper *"Large Language Models and University Students' Critical Thinking: An Exploratory Crossover Study."*

- **Design:** Randomized 2-sequence crossover pilot ($N = 12$ undergraduate volunteers) comparing argument-evaluation performance with LLM access vs. without LLM access, followed by an unaided delayed task two days later (36 total responses).
- **Rubric:** Four analytic criteria adapted from Facione (1990)—*Assumptions*, *Evidence*, *Counterarguments*, and *Conclusion*—each rated from 1 to 4 (total score 4–16).
- **Key Findings:** Responses written with an LLM scored higher on average ($11.67$ vs. $6.33$ out of $16$; mean within-person difference $+5.33$, $95\%$ CI $[3.25, 7.42]$, paired $t(11) = 5.62, p < .001$), whereas follow-up unaided scores ($5.58$) remained close to initial unaided scores. Two independent human raters scored all 36 anonymised responses blind to condition ($\text{Cohen's }\kappa = 0.86$, quadratic weighted $\kappa = 0.95$, $r = 0.98$).

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `analysis.py` | Python script that transcribes the criterion-level scores from Table A1, generates `scores.csv`, and recomputes all descriptive statistics, 95% confidence intervals, paired $t$-tests, exact Wilcoxon signed-rank tests, exact sign tests, period/carryover Welch tests, and criterion-level comparisons reported in Sections 3.2–3.5. |
| `scores.csv` | Participant-level total scores (`P1`–`P12`) across Session 1 (`S1`), Session 2 (`S2`), and Follow-up (`FU`), along with condition totals (`AI`, `NOAI`) and within-person difference columns. |
| `rater_agreement_anonymised.xlsx` | Independent human rater workbook containing the four-criterion scoring rubric, independent ratings from Rater 1 and Rater 2 across all 36 anonymised responses ($144$ criterion ratings), inter-rater agreement metrics ($\kappa$, weighted $\kappa$, $r$), and condition-guess blinding check results. *(Note: Original survey-entry codes are excluded to protect participant anonymity.)* |

---

## Reproduction Instructions

### 1. Requirements
- Python 3.9+
- Required packages: `numpy`, `pandas`, `scipy`

Install dependencies via pip:
```bash
pip install numpy pandas scipy
```

### 2. Run the Analysis
Execute the script from the repository root:
```bash
python analysis.py
```
Running `analysis.py` writes `scores.csv` and `stats.json` and prints all statistical outputs reported in the manuscript to the console.

---

## Privacy & Ethics Note

In accordance with informed consent and participant privacy terms, raw free-text responses and temporary survey entry codes are omitted from this public repository because short written responses from a 12-student volunteer sample could risk re-identification. Evaluators may request restricted inspection of the raw free-text responses directly from the author.
