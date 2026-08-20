# AquaSense | Water Quality Analytics Platform

Live Link: https://water-safety-om-shah.streamlit.app

AquaSense is an enterprise Machine Learning diagnostic tool built with Streamlit and Python. It evaluates water potability, detects chemical toxicity hazards, and screens for regulatory compliance using a Random Forest classification model trained on water laboratory parameters.

---

## Key Features

- **Interactive Presets**: Quick-load predefined water parameter profiles (Potable Tap Water, Heavy Metal Contaminated, Microbial Risk) directly into input controls.
- **Grouped Parameter Form**: Parameter inputs organized logically into distinct operational tabs:
  - Metals & Heavy Elements
  - Disinfectants, Salts & Radiation
  - Biological Indicators
- **Instant Risk Assessment**: Evaluates overall sample safety, outputs class probabilities, and displays model certainty index.
- **Threshold Compliance Screening**: Highlights specific chemical and biological parameters exceeding EPA/WHO regulatory limits.
- **Exportable Diagnostics**: Generates downloadable text summary reports for each evaluated sample.
- **Reference Guide**: Built-in water safety threshold reference and regulatory documentation.

---

## Machine Learning Model Overview

The diagnostic engine utilizes a **Random Forest Classifier** trained on 8,000 water samples evaluating 20 core chemical and biological parameters.

### Performance Metrics
- **Overall Accuracy**: ~95.25% (Test Set)
- **Unsafe Water Recall (Class 0)**: 99% (Calibrated to minimize hazardous false negatives)
- **Safe Water Precision (Class 1)**: 93%

---

## Input Features & Regulatory Baseline

| Feature | Label | Unit | Max Permissible Limit |
| :--- | :--- | :--- | :--- |
| `aluminium` | Aluminium | mg/L | 0.20 |
| `ammonia` | Ammonia | mg/L | 0.50 |
| `arsenic` | Arsenic | mg/L | 0.010 |
| `barium` | Barium | mg/L | 2.0 |
| `cadmium` | Cadmium | mg/L | 0.003 |
| `chloramine` | Chloramine | mg/L | 4.0 |
| `chromium` | Chromium | mg/L | 0.050 |
| `copper` | Copper | mg/L | 2.0 |
| `flouride` | Fluoride | mg/L | 1.5 |
| `bacteria` | Bacteria | CFU/100mL | 0.0 |
| `viruses` | Viruses | units | 0.0 |
| `lead` | Lead | mg/L | 0.010 |
| `nitrates` | Nitrates | mg/L | 50.0 |
| `nitrites` | Nitrites | mg/L | 3.0 |
| `mercury` | Mercury | mg/L | 0.006 |
| `perchlorate` | Perchlorate | µg/L | 15.0 |
| `radium` | Radium | pCi/L | 5.0 |
| `selenium` | Selenium | mg/L | 0.040 |
| `silver` | Silver | mg/L | 0.10 |
| `uranium` | Uranium | mg/L | 0.030 |

---
