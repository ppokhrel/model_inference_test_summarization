import boto3
import json
import time
import statistics
import csv
from datetime import datetime
from pathlib import Path

runtime = boto3.client("sagemaker-runtime", region_name="us-west-2")

def write_metrics_to_csv(metrics, csv_filename="inference_results.csv"):
    """
    Writes metrics to a CSV file, creating it with headers if it doesn't exist.
    """
    csv_path = Path(csv_filename)
    file_exists = csv_path.exists()

    with open(csv_path, mode='a', newline='') as f:
        fieldnames = [
            "test_name", "timestamp", "input_tokens", "max_new_tokens",
            "batch_size", "instance_type", "client_latency_ms",
            "model_latency_ms", "response_tokens"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(metrics)

def measure_latency(test_name, input_text, response, client_latency_seconds, max_new_tokens, instance_type, batch_size):
    """
    Outputs a JSON line with latency metrics for a single inference request.
    """
    timestamp = datetime.now().isoformat()

    # Estimate input tokens (rough approximation: ~4 chars per token)
    # For batches, calculate total tokens across all inputs
    if isinstance(input_text, list):
        input_tokens = sum(len(text) // 4 for text in input_text)
    else:
        input_tokens = len(input_text) // 4

    # Parse response body
    result_json = json.loads(response["Body"].read().decode())

    # Estimate response tokens from the summary text
    # Handle both single and batch responses
    if isinstance(result_json, list):
        response_tokens = sum(len(item.get("summary_text", "")) // 4 for item in result_json)
    else:
        response_tokens = len(result_json.get("summary_text", "")) // 4

    # Convert client latency to milliseconds
    client_latency_ms = int(client_latency_seconds * 1000)

    # Extract model latency from response headers if available
    model_latency_ms = None
    response_metadata = response.get("ResponseMetadata", {})
    headers = response_metadata.get("HTTPHeaders", {})

    # Check for custom timing headers (SageMaker may include these)
    if "x-amzn-sagemaker-model-latency" in headers:
        model_latency_ms = int(headers["x-amzn-sagemaker-model-latency"])
    elif "x-amzn-invoked-production-variant" in headers:
        # Model latency might not be directly available, use client latency as fallback
        model_latency_ms = client_latency_ms - 50  # Approximate network overhead
    else:
        model_latency_ms = 0  # Estimate

    # Build the metrics object
    metrics = {
        "test_name": test_name,
        "timestamp": timestamp,
        "input_tokens": input_tokens,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "instance_type": instance_type,
        "client_latency_ms": client_latency_ms,
        "model_latency_ms": model_latency_ms,
        "response_tokens": response_tokens
    }

    # Output as JSON line
    print(json.dumps(metrics))

    return metrics

short_text = "AI is transforming industries by enabling automation and insights."

medium_text = """
Artificial intelligence has seen rapid growth in recent years, with applications
ranging from healthcare to finance. Machine learning models can now process vast
amounts of data, uncover patterns, and support decision-making in ways that were
previously impossible.
"""

long_text = """
When you send an inference request from your laptop to a SageMaker-hosted model, you are triggering a carefully orchestrated chain of cloud services that work together in milliseconds to deliver a prediction. Your local code, usually written with the AWS SDK like boto3, creates an HTTPS request that is cryptographically signed using your IAM credentials to prove you are authorized to use the endpoint. That request travels over the internet to the SageMaker runtime API, which acts as a managed gateway rather than the place where the model actually runs. The endpoint layer validates authentication, applies routing logic, and selects one of the provisioned ML instances behind the endpoint, similar to how a smart load balancer distributes traffic. Each of those instances is essentially an EC2 machine dedicated to inference and running a Docker container that holds your model and inference code. SageMaker forwards the request body internally to the container using HTTP, typically targeting the /invocations path exposed by the containerized server. Inside the container, your inference script parses the incoming payload, converts it into the format expected by the model, and ensures the model artifact is already loaded in memory for low-latency predictions. The actual machine learning computation happens here, whether it's a neural network forward pass, a tree ensemble evaluation, or a custom algorithm you packaged. Once the model produces an output, the container formats the result—often as JSON—and sends an HTTP response back to the SageMaker endpoint layer. The endpoint then relays that response over HTTPS back across the internet to your laptop, completing the round trip. Throughout this process, AWS manages infrastructure concerns like instance health checks, scaling, and network reliability, while you focus on model logic and container behavior. If multiple instances are deployed, the endpoint can distribute traffic among them to handle higher throughput or provide fault tolerance. Latency is influenced by network travel time, routing overhead, and the model's own compute cost, which is why instance choice and model optimization matter. Conceptually, SageMaker is the managed traffic controller, while your container is the brain doing the thinking.
"""

iterations = 30
latencies = []

# Configure test parameters
batch_size = 8  # Set to 1 for single inference, >1 for batch inference
input_text = [short_text] * batch_size  # Create batch of texts
input_type = "short"     # Change to: "short", "medium", or "long"
instance_type = "ml.g5.xlarge"
max_new_tokens = 30
min_length = 10

test_name = f"{input_type}_batch_{batch_size}_max_length_{max_new_tokens}_min_{min_length}"

payload = {
    "inputs" : input_text,
    "parameters" : {
        "max_length": max_new_tokens,
        "min_length": min_length,
        "do_sample": False

    }
}

for i in range(iterations):
    start_time = time.time()
    response = runtime.invoke_endpoint(
        EndpointName="huggingface-pytorch-inference-2026-02-13-17-03-15-412",
        ContentType="application/json",
        Body=json.dumps(payload)
    )
    end_time = time.time()

    latency = end_time - start_time

    latencies.append(latency)

    # Output JSON metrics for this request
    metrics = measure_latency(
        test_name=test_name,
        input_text=input_text,
        response=response,
        client_latency_seconds=latency,
        max_new_tokens=max_new_tokens,
        instance_type=instance_type,
        batch_size=batch_size
    )

    # Write metrics to CSV file
    write_metrics_to_csv(metrics)

print(f"\n--- Statistics ---")
print(f"Average latency: {statistics.mean(latencies):.4f} seconds")
print(f"Median latency: {statistics.median(latencies):.4f} seconds")
print(f"Min latency: {min(latencies):.4f} seconds")
print(f"Max latency: {max(latencies):.4f} seconds")
print(f"Std deviation: {statistics.stdev(latencies):.4f} seconds")
print(f"\nResults written to: inference_results.csv")
