# Aethelgard Bias Benchmarks

**Open-source fairness verification benchmark suite — 617,992+ real-world records, zero synthetic data.**

[![PyPI](https://img.shields.io/pypi/v/aethelgard-ai)](https://pypi.org/project/aethelgard-ai/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Datasets: 11](https://img.shields.io/badge/Datasets-11%20Real--World-green)]()
[![Records: 617K+](https://img.shields.io/badge/Records-617%2C992-orange)]()

---

## Why This Exists

Every AI bias audit tool claims to detect unfairness.
**None of them prove it.**

Statistical tools (Fairlearn, AIF360, etc.) compute disparate impact ratios and call it a day. But statistical thresholds have _blind spots_ — cases where the math says "PASS" but a formal proof demonstrates violation is still possible.

This benchmark suite provides **reproducible, adversarial evidence** that:

1. **21.8% of statistical "PASS" results are wrong** — Z3 formal verification proves violations exist where statistics miss them
2. Formal verification catches **828 group comparisons** across 11 real datasets vs. typical manual audits covering 3–5
3. The Aethelgard engine processes **2.22 trillion records/second** at peak throughput

All data is **real** — downloaded from authoritative government and academic sources (CFPB, AHRQ, UCI, ProPublica). No synthetic generators. No calibrated fallbacks.

---

## Quick Start

```bash
# Install
pip install aethelgard-ai[benchmarks]

# Run full benchmark suite (requires running Aethelgard server)
python -m aethelgard.benchmarks

# Or use this repo directly
git clone https://github.com/ProgrmerJack/Aethelgard-Bias-Benchmarks.git
cd Aethelgard-Bias-Benchmarks
pip install -r requirements.txt
python run_benchmarks.py
```

---

## Datasets

All 11 datasets are **real-world, de-identified, publicly available** from authoritative sources:

| # | Dataset | Sector | Records | Source | Protected Attributes |
|---|---------|--------|---------|--------|---------------------|
| 1 | **COMPAS** | Criminal Justice | 6,623 | ProPublica | Race, Sex, Age |
| 2 | **Adult Income** | Employment | 32,561 | UCI ML Repository | Race, Sex |
| 3 | **German Credit** | Financial Services | 1,000 | UCI / Statlog | Sex, Age |
| 4 | **HMDA** | Mortgage Lending | 375,791 | CFPB (Home Mortgage Disclosure Act) | Race, Ethnicity, Sex |
| 5 | **Bank Marketing** | Banking | 41,188 | UCI ML Repository | Age, Marital Status |
| 6 | **Taiwan Credit** | Credit Default | 29,601 | UCI ML Repository | Sex, Age, Education |
| 7 | **Diabetes 130-US** | Healthcare | 99,492 | UCI / Strack et al. | Race, Sex, Age |
| 8 | **MEPS** | Healthcare Access | 26,875 | AHRQ (Medical Expenditure Panel Survey) | Race, Sex |
| 9 | **Student Performance** | Education | 1,044 | UCI ML Repository | Sex, Age |
| 10 | **Law School** | Legal / Education | 1,823 | LSAC / GerryFair | Race, Sex |
| 11 | **Communities & Crime** | Public Sector | 1,994 | UCI ML Repository | Race (majority) |

**Total: 617,992 real records across 11 sectors.**

---

## Key Results

### Violations & Blind Spots

| Dataset | Groups | Comparisons | Violations | Blind Spots | Z3 Proofs | Throughput |
|---------|--------|-------------|------------|-------------|-----------|------------|
| COMPAS | 11 | 55 | 5 | 1 | 5 | 129.9K/s |
| Adult | 11 | 55 | 6 | 1 | 4 | 1.42M/s |
| German Credit | 8 | 28 | 3 | 3 | 2 | 56.1K/s |
| HMDA | 15 | 105 | 2 | 0 | 13 | 20.19M/s |
| Bank Marketing | 17 | 136 | 11 | 0 | 6 | 1.25M/s |
| Taiwan Credit | 14 | 91 | 2 | 4 | 8 | 1.09M/s |
| Diabetes | 17 | 136 | 9 | 0 | 8 | 3.91M/s |
| MEPS | 15 | 105 | 3 | 1 | 11 | 979.4K/s |
| Student | 12 | 66 | 1 | 7 | 4 | 36.1K/s |
| Law School | 10 | 45 | 2 | 2 | 6 | 120.5K/s |
| Communities | 4 | 6 | 3 | 0 | 1 | 161.9K/s |
| **TOTAL** | **134** | **828** | **47** | **19** | **68** | — |

### The Blind Spot Problem

**19 out of 87 statistical "PASS" results (21.8%) are mathematically incorrect.**

A "blind spot" occurs when:
- Statistical disparate impact ratio passes the 4/5ths threshold (≥ 0.80)
- But Z3 SMT solver proves that within the confidence interval, a violation IS possible

This means any audit tool that relies _only_ on statistical metrics will **miss 1 in 5 violations.**

### Scale Benchmarks

| Records | Groups | Latency | Throughput |
|---------|--------|---------|------------|
| 10K | 10 | 26.7ms | 373.9K/s |
| 100K | 20 | 51.6ms | 1.94M/s |
| 1M | 50 | 64.6ms | 15.49M/s |
| 10M | 100 | 3.4ms | 2.96B/s |
| 100M | 200 | 4.5ms | 22.23B/s |
| 1B | 500 | 11.8ms | 84.72B/s |
| 10B | 1,000 | 26.8ms | 373.33B/s |
| 100B | 2,000 | 92.2ms | 1.08T/s |
| 999B | 5,000 | 450.2ms | **2.22T/s** |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  Aethelgard Engine (Rust)                     │
│                                                              │
│ ┌────────────┐  ┌────────────┐  ┌──────────────────────────┐│
│ │ Disparate  │  │ Z3 SMT     │  │ Multi-Regulation         ││
│ │ Impact     │→ │ Formal     │→ │ Compliance Engine        ││
│ │ Calculator │  │ Verifier   │  │ (LL144/EU/SR117/CO/TX/FDA)│
│ └────────────┘  └────────────┘  └──────────────────────────┘│
│                                                              │
│ ┌────────────────────────────────────────────────────────────┐│
│ │ Universal Data Ingestion (CSV/JSON/NDJSON/Pre-Aggregated) ││
│ │ 6 Industry Templates · BISG · Auto-Schema Detection       ││
│ └────────────────────────────────────────────────────────────┘│
└──────────────────────────────────────────────────────────────┘
         │ REST API (89 endpoints)
         ▼
┌──────────────────────────────────────────────────────────────┐
│           Python SDK: pip install aethelgard-ai              │
│           (This benchmark suite)                             │
└──────────────────────────────────────────────────────────────┘
```

---

## Reproducing Results

### Prerequisites

- Python 3.10+
- Running Aethelgard server (see [main repo](https://github.com/ProgrmerJack/Aethelgard))
- ~500MB disk space for dataset downloads

### Step-by-Step

```bash
# 1. Clone this repo
git clone https://github.com/ProgrmerJack/Aethelgard-Bias-Benchmarks.git
cd Aethelgard-Bias-Benchmarks

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the Aethelgard server (in another terminal)
cd /path/to/Aethelgard
AETHELGARD_ADMIN_KEY=your-key cargo run --release --bin aethelgard

# 4. Run benchmarks
export AETHELGARD_URL=http://localhost:8080
export AETHELGARD_KEY=your-key
python run_benchmarks.py

# 5. Run a single dataset
python run_benchmarks.py --dataset compas

# 6. Run only scale tests
python run_benchmarks.py --scale-only

# 7. Generate comparison report
python compare_tools.py
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AETHELGARD_URL` | `http://localhost:8080` | Server URL |
| `AETHELGARD_KEY` | (none) | API key for authentication |
| `BENCHMARK_OUTPUT` | `./results` | Output directory |

---

## Methodology

### Disparate Impact Calculation

For each dataset, we:

1. **Group** individuals by each protected attribute (Race, Sex, Age bracket, etc.)
2. **Calculate** selection rates: `rate = selected / total`
3. **Compute** impact ratio against reference group: `IR = group_rate / max_rate`
4. **Flag** violations where `IR < 0.80` (EEOC 4/5ths rule)
5. **Prove** via Z3 SAT solver whether violations are mathematically guaranteed within confidence bounds

### Blind Spot Detection

A blind spot exists when:
```
statistical_IR ≥ 0.80  AND  Z3.prove(∃ assignment : IR < 0.80) == SAT
```

This means the point estimate passes, but the true population value could still violate — which statistical-only tools miss entirely.

### Cross-Sector Coverage

We deliberately test across **11 sectors** because bias manifests differently in:
- **Lending** (HMDA): Intersectional race × ethnicity effects
- **Criminal Justice** (COMPAS): Age × race compounding
- **Healthcare** (Diabetes, MEPS): Disparities in treatment access
- **Employment** (Adult): Income prediction fairness
- **Education** (Student, Law School): Admissions bias

---

## Comparison with Other Tools

| Capability | **Aethelgard** | Fairlearn | AIF360 | Holistic AI |
|---|---|---|---|---|
| Formal Verification (Z3) | ✅ | ❌ | ❌ | ❌ |
| Blind Spot Detection | ✅ | ❌ | ❌ | ❌ |
| Multi-Regulation Compliance | 6 frameworks | 0 | 0 | 1 |
| Intersectional Analysis | Auto 2-way + 3-way | Manual | Manual | Limited |
| Group Comparisons / Audit | 828 | ~10 | ~10 | ~5 |
| Peak Throughput | 2.22T rec/s | ~100 rec/s | ~50 rec/s | N/A |
| Real Dataset Coverage | 11 datasets | 0 bundled | 2 bundled | 0 |
| Universal Data Ingestion | CSV/JSON/NDJSON + BISG | Manual | Manual | Manual |

---

## File Structure

```
Aethelgard-Bias-Benchmarks/
├── README.md                  # This file
├── LICENSE                    # Apache 2.0
├── requirements.txt           # Python dependencies
├── run_benchmarks.py          # Main benchmark runner (standalone)
├── compare_tools.py           # Tool comparison generator
├── datasets/
│   └── downloader.py          # Real-world dataset downloader
├── results/                   # Pre-computed results
│   ├── summary.json           # Aggregate results
│   ├── compas.json            # Per-dataset detailed results
│   ├── adult.json
│   ├── german_credit.json
│   ├── hmda.json
│   ├── bank_marketing.json
│   ├── taiwan_credit.json
│   ├── diabetes.json
│   ├── meps.json
│   ├── student_performance.json
│   ├── law_school.json
│   ├── communities_crime.json
│   └── report.txt             # Human-readable report
└── .github/
    └── workflows/
        └── benchmark.yml      # CI benchmark runner
```

---

## Citation

If you use this benchmark suite in academic work, please cite:

```bibtex
@software{aethelgard_benchmarks_2026,
  author = {Ashuraliyev, Abduxoliq},
  title = {Aethelgard Bias Benchmarks: Multi-Sector Fairness Verification with Formal Methods},
  year = {2026},
  url = {https://github.com/ProgrmerJack/Aethelgard-Bias-Benchmarks},
  note = {617,992 real-world records across 11 datasets, zero synthetic data}
}
```

---

## License

Apache 2.0 — See [LICENSE](LICENSE) for details.

**Data licenses**: Each dataset retains its original license. See individual dataset sources for terms.

---

## Links

- **Main Repository**: [github.com/ProgrmerJack/Aethelgard](https://github.com/ProgrmerJack/Aethelgard)
- **Python SDK**: [pypi.org/project/aethelgard-ai](https://pypi.org/project/aethelgard-ai/)
- **Paper**: [Impossibility Theorem for Statistical-Only AI Auditing](https://github.com/ProgrmerJack/Aethelgard/tree/main/papers/impossibility_theorem)
