# SageMaker Text Summarization Inference Benchmark

A benchmarking tool for measuring inference latency of text summarization models deployed on AWS SageMaker. This project helps analyze model performance across different text sizes, batch configurations, and instance types.

## Overview

This tool performs repeated inference requests to a SageMaker endpoint hosting a Hugging Face summarization model and collects detailed latency metrics. The results are stored in CSV format for analysis and visualization.

## Features

- Measure client-to-endpoint latency
- Track model inference time
- Support for batch inference testing
- Test with different text sizes (short, medium, long)
- Configurable model parameters (max_length, min_length, sampling)
- Automatic token estimation
- Statistical summary (mean, median, min, max, std deviation)
- CSV output for further analysis

## Requirements

- Python >= 3.14
- AWS Account with SageMaker access
- Configured AWS credentials
- boto3 >= 1.42.45

## Installation

Using uv (recommended):
```bash
uv sync
```

Or with pip:
```bash
pip install boto3
```

## Configuration

Before running, update the following parameters in `main.py`:

1. **Endpoint Name**: Update line 128 with your SageMaker endpoint
   ```python
   EndpointName="your-endpoint-name"
   ```

2. **Test Configuration** (lines 106-111):
   ```python
   batch_size = 8              # Number of texts per request
   input_type = "short"        # "short", "medium", or "long"
   instance_type = "ml.g5.xlarge"
   max_new_tokens = 30
   min_length = 10
   ```

3. **Iterations** (line 102):
   ```python
   iterations = 30  # Number of test runs
   ```

## Usage

Run the benchmark:
```bash
python main.py
```

The script will:
1. Send configured number of inference requests
2. Print JSON metrics for each request
3. Display statistical summary
4. Save results to `inference_results.csv`

## Output

### Console Output
Each request outputs JSON metrics:
```json
{
  "test_name": "short_batch_8_max_length_30_min_10",
  "timestamp": "2026-02-11T09:34:35.655674",
  "input_tokens": 16,
  "max_new_tokens": 30,
  "batch_size": 8,
  "instance_type": "ml.g5.xlarge",
  "client_latency_ms": 4326,
  "model_latency_ms": 4276,
  "response_tokens": 16
}
```

### CSV Output
Results are appended to `inference_results.csv` with columns:
- test_name
- timestamp
- input_tokens
- max_new_tokens
- batch_size
- instance_type
- client_latency_ms
- model_latency_ms
- response_tokens

## Test Scenarios

The project includes three pre-defined text inputs:

**Short Text** (16 tokens):
> "AI is transforming industries by enabling automation and insights."

**Medium Text** (~80 tokens):
> Technical content about AI growth in healthcare and finance.

**Long Text** (~400 tokens):
> Detailed explanation of SageMaker inference architecture.

## Example Results

Testing with `ml.g5.xlarge` instance, batch_size=1:
- Average latency: ~2.4 seconds
- Median latency: ~2.4 seconds
- First request (cold start): ~4.3 seconds
- Subsequent requests: ~2.4 seconds

## Analysis Tips

1. **Cold Start Impact**: First request typically shows higher latency
2. **Batch Processing**: Compare single vs batch inference throughput
3. **Text Length**: Analyze how input size affects latency
4. **Instance Types**: Compare performance across different instance types
5. **Token Generation**: Correlate max_new_tokens with response time

## AWS Costs

Be aware that running SageMaker endpoints incurs costs:
- Instance hours (varies by instance type)
- Data transfer
- Remember to delete endpoints when not in use

## License

This project is for experimental and educational purposes.

## Contributing

Feel free to submit issues or pull requests for improvements.
