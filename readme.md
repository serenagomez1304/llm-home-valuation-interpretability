# LLM Home Valuation Interpretability Study

Research Assistant Application Task for Prof. Nikhil Malik

## Overview

This project analyzes LLM-based home valuation using Llama 3.3 via Groq API. It compares AI-generated estimates against actual comparable sale prices and provides observability insights into how different prompts affect valuation estimates.

## Project Structure

```
├── main.py                          # Main analysis script
├── RA_Application_Task.csv          # Input data (38 homes)
├── requirements.txt                 # Python dependencies
└── results/                         # Output folder
    ├── comparison_results.csv       # Comparison of AI vs actual prices
    ├── telemetry_analysis.json      # Observability/telemetry data
    ├── detailed_responses.json      # All LLM responses
    ├── analysis_visualization.png   # Visualization plots
    └── summary_report.txt           # Summary of findings
```

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set Groq API key:
```bash
export GROQ_API_KEY='your_api_key_here'
```

3. Run analysis:
```bash
python main.py
```

## Methodology

### Step 1: Data Loading
- Load 38 comparable home sales data
- Features: bedrooms, bathrooms, lot size, year built, sale price

### Step 2: LLM Estimation
- Generate 5 different prompt variants per home
- Use Llama 3.3-70B via Groq API
- Collect multiple estimates to measure variance

### Step 3: Comparison
- Compare mean LLM estimates with actual sale prices
- Calculate error metrics (MAE, percentage error)
- Analyze estimation variance across prompts

### Step 4: Observability
- Track all API calls with OpenTelemetry
- Measure prompt sensitivity
- Analyze token usage and efficiency
- Identify which prompts produce highest/lowest estimates

## Key Findings

The analysis reveals:
- How different prompt phrasings affect LLM valuations
- Variance in estimates as a measure of model uncertainty
- Relationship between home features and prompt sensitivity
- Token efficiency and cost metrics

See `results/summary_report.txt` for detailed findings.

## Requirements

- Python 3.8+
- Groq API key (free tier available)
- See requirements.txt for package dependencies

## Author

Serena Gomez
serenag@andrew.cmu.edu
CMU [Department/Program]# llm-home-valuation-interpretability
