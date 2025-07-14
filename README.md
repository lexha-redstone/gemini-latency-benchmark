# Gemini 2.5 Performance Benchmark with Thinking Mode

A comprehensive performance benchmarking tool for Google's Gemini 2.5 models, implementing the methodology from [Artificial Analysis](https://artificialanalysis.ai/methodology/performance-benchmarking) with advanced thinking mode support.

## Overview

This benchmark measures key performance metrics following industry standards:

- **Time to First Token (TTFT)**: Latency from request to first response token
- **Output Speed**: Tokens generated per second after first token
- **Total Response Time**: Calculated time for 100 output tokens
- **Thinking Mode Metrics**: Separate measurement of reasoning vs. content generation

## Supported Models

Focused on the latest Gemini 2.5 series with thinking mode support:

**Gemini API Models:**
- **gemini-2.5-pro**: Most capable model with advanced reasoning
- **gemini-2.5-flash**: Fast model with thinking capabilities  
- **gemini-2.5-flash-lite-preview-06-17**: Lightweight preview model

**Vertex AI Models:**
- **gemini-2.5-pro**: Most capable model with advanced reasoning
- **gemini-2.5-flash**: Fast model with thinking capabilities
- **gemini-2.5-flash-lite-preview-06-17**: Lightweight preview model

All models support thinking mode with configurable reasoning budgets.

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

2. Create a `.env` file with your configuration:
```bash
cp .env.example .env
# Edit .env with your API keys and project settings
```

3. Set up Google Cloud authentication (for Vertex AI):
```bash
gcloud auth application-default login
gcloud config set project YOUR_PROJECT_ID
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

The system tests Gemini 2.5 series models across both providers:

**Gemini API Models:**
- Gemini 2.5 Pro (`gemini-2.5-pro`)
- Gemini 2.5 Flash (`gemini-2.5-flash`)
- Gemini 2.5 Flash Lite Preview (`gemini-2.5-flash-lite-preview-06-17`)

**Vertex AI Models:**
- Gemini 2.5 Pro (`gemini-2.5-pro`) - Region: us-central1
- Gemini 2.5 Flash (`gemini-2.5-flash`) - Region: us-central1
- Gemini 2.5 Flash Lite Preview (`gemini-2.5-flash-lite-preview-06-17`) - Region: global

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

### Environment Variables (.env file)

Create a `.env` file with your configuration:

```bash
# API Keys
GEMINI_API_KEY=your_gemini_api_key_here

# Google Cloud Project Configuration  
PROJECT_ID=your_project_id
LOCATION=us-central1

# Model Parameters (Artificial Analysis methodology)
TEMPERATURE=0          # Deterministic for consistent results
TOP_P=1.0

# Benchmark Configuration
CONCURRENT_REQUESTS=1,5,10    # Concurrency levels to test

# Thinking Mode Configuration (Optional)
THINKING_MODE_ENABLED=false
THINKING_BUDGETS=4000,8000,16000,32000

# AA Methodology Settings
AA_WARMUP_REQUESTS=3   # Warmup requests before measurement
AA_SAMPLE_SIZE=10      # Number of samples per test
```

### Model Regions

- **gemini-2.5-pro**: us-central1
- **gemini-2.5-flash**: us-central1  
- **gemini-2.5-flash-lite-preview-06-17**: global

### Thinking Mode Budgets

- **none**: No thinking mode (baseline)
- **low**: 4,000 tokens
- **medium**: 8,000 tokens
- **high**: 16,000 tokens
- **max**: 32,000 tokens

## Project Structure

```
gemini-benchmark/
├── src/                          # Main source code
│   ├── __init__.py
│   ├── config.py                 # Configuration and workload definitions
│   ├── base.py                   # Base classes and utilities
│   ├── model_manager.py          # Multi-model management system
│   ├── client.py                 # Unified Google GenAI client
│   ├── cli_utils.py              # CLI utilities and interface
│   ├── prompt_generator.py       # Prompt generation for different sizes
│   ├── analyzer.py               # Results analysis and reporting
│   └── benchmark_runner.py       # Main benchmark coordination
├── benchmark.py                  # Unified CLI interface (recommended)
├── run_multi_model_benchmark.py  # Multi-model benchmark runner
├── run_benchmark.py              # Interactive benchmark runner
├── run_gemini_only.py            # All Gemini models
├── run_vertex_only.py            # All Vertex models
├── visualize_results.py          # Results visualization
├── test_thinking_mode.py         # Thinking mode testing
├── pyproject.toml                # Project dependencies
├── .env                          # Environment configuration
└── README.md
```

## Output Files

The benchmark generates:

- `benchmark_results_[timestamp].json`: Raw benchmark data
- `benchmark_results_[timestamp].csv`: Results in CSV format
- `benchmark_results_[timestamp]_report.txt`: Formatted analysis report
- `benchmark.log`: Execution logs
- `plots/`: Visualization charts (when using visualize_results.py)

## Vertex AI vs AI Studio Comparison

This benchmark provides an **apples-to-apples comparison** between Google's two API endpoints for accessing identical Gemini 2.5 models:

### What We're Comparing

**Vertex AI** (Google Cloud):
- Enterprise-grade API with enhanced security and compliance
- Requires Google Cloud Project and authentication
- Regional deployment with specific model endpoints
- Part of Google Cloud infrastructure

**AI Studio** (Gemini API):
- Direct consumer/developer API from Google
- Simple API key authentication
- Streamlined access for rapid prototyping
- Optimized for ease of use

### Comparison Methodology

**Identical Test Conditions:**
- Same exact models: `gemini-2.5-pro`, `gemini-2.5-flash`, `gemini-2.5-flash-lite-preview-06-17`
- Same prompts from `performance-prompts.xlsx`
- Same workload configurations (100, 1K, 10K, 100K tokens)
- Same model parameters: Temperature=0, Top-P=1.0
- Same concurrency levels: 1, 5, 10 parallel requests
- Same thinking mode budgets when applicable

**Performance Metrics Compared:**
- **Time to First Token (TTFT)**: Latency from request to first response
- **Output Speed**: Tokens generated per second after first token  
- **Total Response Time**: End-to-end request completion time
- **Thinking Performance**: Separate measurement of reasoning vs content generation
- **Error Rates**: Request success/failure comparison
- **Token Accuracy**: Input/output token counting precision

**Statistical Analysis:**
- Median values for central tendency
- 95th percentile for tail latency
- Error rate percentages
- Sample sizes per test condition

### Key Differences Measured

1. **Network Latency**: Regional routing differences between providers
2. **Infrastructure Performance**: Backend processing speed variations
3. **Rate Limiting**: Different throttling behaviors under load
4. **Reliability**: Comparative error rates and failure modes
5. **Thinking Mode Efficiency**: Reasoning performance across endpoints

This comparison helps determine which endpoint provides better performance for your specific use case while using identical underlying models.

## Methodology

Based on [Artificial Analysis benchmarking methodology](https://artificialanalysis.ai/methodology/performance-benchmarking):

1. **Accurate Token Counting**: Uses Google GenAI SDK for precise token measurement
2. **Workload Varieties**: Tests 100, 1K, 10K, and 100K input token scenarios  
3. **Proper Output Limits**: Follows AA methodology for output token targets
4. **Concurrent Testing**: Evaluates performance under different load conditions
5. **Statistical Analysis**: Reports median values and 95th percentiles
6. **Streaming Measurement**: Accurately captures TTFT and output speed
7. **Provider Isolation**: Each provider tested independently with identical conditions

## Example Output

```
VERTEX AI vs AI STUDIO BENCHMARK RESULTS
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
│ AI Studio   │ 100 tokens    │ 0.845          │ 42.3             │ 1.234        │ 298             │ 300              │ 9       │
│ AI Studio   │ 1000 tokens   │ 1.123          │ 38.7             │ 1.567        │ 987             │ 1000             │ 9       │
│ Vertex AI   │ 100 tokens    │ 0.923          │ 39.1             │ 1.345        │ 295             │ 300              │ 9       │
│ Vertex AI   │ 1000 tokens   │ 1.234          │ 36.4             │ 1.678        │ 1015            │ 1000             │ 9       │
└─────────────┴───────────────┴─────────────────┴──────────────────┴──────────────┴─────────────────┴──────────────────┴─────────┘

PROVIDER COMPARISON (Same Models, Different Endpoints)
────────────────────────────────────────────────────
AI Studio (Gemini API):
  gemini-2.5-pro: TTFT 0.821s, Speed 45.2 tok/s, Tests: 48
  gemini-2.5-flash: TTFT 0.654s, Speed 52.1 tok/s, Tests: 48
  gemini-2.5-flash-lite: TTFT 0.543s, Speed 58.3 tok/s, Tests: 48

Vertex AI (Google Cloud):
  gemini-2.5-pro: TTFT 0.943s, Speed 41.3 tok/s, Tests: 48
  gemini-2.5-flash: TTFT 0.712s, Speed 49.8 tok/s, Tests: 48
  gemini-2.5-flash-lite: TTFT 0.589s, Speed 55.1 tok/s, Tests: 48

THINKING MODE COMPARISON
────────────────────────
AI Studio vs Vertex AI (medium budget: 8,000 tokens):
  AI Studio thinking latency: 2.1s avg
  Vertex AI thinking latency: 2.3s avg
  Thinking content quality: Identical (same models)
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