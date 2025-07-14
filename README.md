# Gemini 2.5 Performance Benchmark with Thinking Mode

A comprehensive performance benchmarking tool for Google's Gemini 2.5 models, implementing the methodology from [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) with advanced thinking mode support.

## Overview

This benchmark measures key performance metrics following industry standards:

- **Time to First Token (TTFT)**: Latency from request to first response token
- **Output Speed**: Tokens generated per second after first token
- **Total Response Time**: Calculated time for 100 output tokens
- **Thinking Mode Metrics**: Separate measurement of reasoning vs. content generation

## Supported Models

Focused on the latest Gemini 2.5 series:
- **gemini-2.5-pro**: Most capable model with advanced reasoning
- **gemini-2.5-flash**: Fast model with thinking capabilities  
- **gemini-2.5-flash-lite-preview-06-17**: Lightweight preview model

## Features

- Tests multiple workload sizes (100, 1K, 10K, 100K input tokens)
- Concurrent request testing (1, 5, 10 parallel requests)
- **Thinking Mode Support**: Stepped budgets (low/medium/high/max)
- Accurate token counting using Google GenAI SDK
- Comprehensive result analysis and visualization
- Automated report generation

## Setup

### Prerequisites

- Python 3.10+
- uv package manager
- Google Cloud Project with Vertex AI API enabled
- Gemini API key

### Installation

1. Install dependencies using uv:
```bash
uv sync
```

2. Set up Google Cloud authentication (for Vertex AI):
```bash
gcloud auth application-default login
gcloud config set project vital-octagon-19612
```

## Usage

### Running the Benchmark

The benchmark supports both traditional and thinking mode testing:

```bash
# Unified CLI (recommended)
python benchmark.py --mode interactive

# Direct mode selection
python benchmark.py --mode full           # All models, both providers
python benchmark.py --mode gemini         # Gemini API only
python benchmark.py --mode vertex         # Vertex AI only

# Thinking mode benchmarks
python benchmark.py --thinking-mode medium --provider gemini
python benchmark.py --thinking-mode high --provider vertex
python benchmark.py --thinking-mode low --provider both

# Legacy scripts (simplified)
python run_gemini_only.py     # Gemini 2.5 models
python run_vertex_only.py     # Vertex AI 2.5 models
python run_multi_model_benchmark.py  # Interactive selection
```

### Thinking Mode Options

Available thinking budget levels:
- **none**: Standard mode without reasoning (baseline)
- **low**: 4,000 token thinking budget
- **medium**: 8,000 token thinking budget  
- **high**: 16,000 token thinking budget
- **max**: 32,000 token thinking budget

The benchmark will:
1. Load prompts from `performance-prompts.xlsx` (or use fallback prompts)
2. Initialize and test Gemini 2.5 models for selected provider(s)
3. Test across all workload sizes with proper output token limits
4. Measure thinking vs. content generation separately (when applicable)
5. Generate comprehensive performance reports with model comparisons
5. Save results to timestamped files

### Multi-Model Support

The system now tests multiple models:

**Gemini API Models:**
- Gemini 1.5 Pro (`gemini-1.5-pro`)
- Gemini 1.5 Flash (`gemini-1.5-flash`)
- Gemini 1.0 Pro (`gemini-1.0-pro`)

**Vertex AI Models:**
- Gemini 1.5 Pro (`gemini-1.5-pro`)
- Gemini 1.5 Flash (`gemini-1.5-flash`)
- Gemini 1.0 Pro (`gemini-1.0-pro`)
- Gemini 1.5 Pro 002 (`gemini-1.5-pro-002`)

### Workload Configuration

Following Artificial Analysis methodology:

- **100 tokens**: 100 input → 300 output tokens
- **1K tokens**: 1,000 input → 1,000 output tokens (default)
- **10K tokens**: 10,000 input → 1,500 output tokens
- **100K tokens**: 100,000 input → 2,000 output tokens

### Visualizing Results

```bash
# Generate performance plots
python visualize_results.py benchmark_results_YYYYMMDD_HHMMSS.json
```

This creates:
- Performance comparison charts
- Metrics heatmaps
- Scaling analysis plots

## Configuration

The benchmark is pre-configured with:

- **Project ID**: vital-octagon-19612
- **Region**: us-central1
- **API Key**: AIzaSyBwyPbwyszOoP1HT4pHE54LUpwfBxKo8Xw
- **Temperature**: 0 (deterministic)
- **Top-p**: 1.0

## Project Structure

```
gemini-benchmark/
├── src/                          # Main source code
│   ├── __init__.py
│   ├── config.py                 # Configuration and workload definitions
│   ├── base.py                   # Base classes and utilities
│   ├── model_manager.py          # Multi-model management system
│   ├── gemini_client.py          # Gemini API client
│   ├── vertex_client.py          # Vertex AI client
│   ├── prompt_generator.py       # Prompt generation for different sizes
│   ├── analyzer.py               # Results analysis and reporting
│   └── benchmark_runner.py       # Main benchmark coordination
├── run_multi_model_benchmark.py  # Multi-model benchmark runner (recommended)
├── run_benchmark.py              # Interactive benchmark runner
├── run_gemini_only.py            # All Gemini models
├── run_vertex_only.py            # All Vertex models
├── visualize_results.py          # Results visualization
├── pyproject.toml                # Project dependencies
└── README.md
```

## Output Files

The benchmark generates:

- `benchmark_results_[timestamp].json`: Raw benchmark data
- `benchmark_results_[timestamp].csv`: Results in CSV format
- `benchmark_results_[timestamp]_report.txt`: Formatted analysis report
- `benchmark.log`: Execution logs
- `plots/`: Visualization charts (when using visualize_results.py)

## Methodology

Based on [Artificial Analysis benchmarking methodology](https://artificialanalysis.ai/methodology/performance-benchmarking):

1. **Accurate Token Counting**: Uses Google GenAI SDK for precise token measurement
2. **Workload Varieties**: Tests 100, 1K, 10K, and 100K input token scenarios  
3. **Proper Output Limits**: Follows AA methodology for output token targets
4. **Concurrent Testing**: Evaluates performance under different load conditions
5. **Statistical Analysis**: Reports median values and 95th percentiles
6. **Streaming Measurement**: Accurately captures TTFT and output speed

## Example Output

```
MULTI-MODEL BENCHMARK RESULTS
====================================================
Generated: 2024-01-15 14:30:22
Total tests run: 144
Successful tests: 140
Error rate: 2.8%

PERFORMANCE SUMMARY
┌─────────────┬───────────────┬─────────────────┬──────────────────┬──────────────┬─────────────────┬──────────────────┬─────────┐
│ Provider    │ Workload      │ Median TTFT (s) │ Median Speed     │ P95 TTFT (s) │ Avg Output      │ Target Output    │ Samples │
│             │               │                 │ (tok/s)          │              │ Tokens          │ Tokens           │         │
├─────────────┼───────────────┼─────────────────┼──────────────────┼──────────────┼─────────────────┼──────────────────┼─────────┤
│ gemini      │ 100 tokens    │ 0.845          │ 42.3             │ 1.234        │ 298             │ 300              │ 9       │
│ gemini      │ 1000 tokens   │ 1.123          │ 38.7             │ 1.567        │ 987             │ 1000             │ 9       │
│ vertex      │ 100 tokens    │ 0.923          │ 39.1             │ 1.345        │ 295             │ 300              │ 9       │
│ vertex      │ 1000 tokens   │ 1.234          │ 36.4             │ 1.678        │ 1015            │ 1000             │ 9       │
└─────────────┴───────────────┴─────────────────┴──────────────────┴──────────────┴─────────────────┴──────────────────┴─────────┘

MODEL PERFORMANCE COMPARISON
────────────────────────────────────
gemini:gemini-1.5-pro:
  Avg TTFT: 0.821s
  Avg Speed: 45.2 tok/s
  Tests: 48

gemini:gemini-1.5-flash:
  Avg TTFT: 0.654s
  Avg Speed: 52.1 tok/s
  Tests: 48

vertex:gemini-1.5-pro:
  Avg TTFT: 0.943s
  Avg Speed: 41.3 tok/s
  Tests: 48
```

## Troubleshooting

### Authentication Issues
```bash
# Re-authenticate with Google Cloud
gcloud auth application-default login
gcloud auth list
```

### Missing Dependencies
```bash
# Reinstall dependencies
uv sync --reinstall
```

### API Quota Issues
- Check Google Cloud Console for quota limits
- Monitor API usage in the Google Cloud Console
- Consider rate limiting adjustments in the code

## License

This project is for benchmarking and educational purposes.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request 