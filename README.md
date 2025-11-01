# Gemini Parallel

A Python package for running Gemini API calls in parallel with MongoDB logging support. Supports text, multimodal (images), and structured output using Pydantic models.

## Features

- **Parallel Processing**: Execute multiple Gemini API calls concurrently with configurable limits
- **Pydantic Integration**: Direct support for Pydantic models in structured output mode
- **MongoDB Logging**: Log each individual API call to MongoDB for tracking and analysis
- **Multiple Modes**: Support for text, multimodal (with images), and structured output
- **Rate Limiting**: Built-in rate limiting and retry logic
- **Progress Tracking**: Visual progress bars with tqdm
- **Automatic Schema Conversion**: Converts Pydantic models to Gemini API schemas automatically

## Installation

```bash
pip install gemini-parallel-mongodb
```

Or install from source:

```bash
git clone https://github.com/miroblog/gemini-parallel
cd gemini-parallel
pip install -e .
```

## Quick Start

### 1. Set Up Environment Variables

Create a `.env` file:

```bash
# Required: Gemini API Key
GEMINI_API_KEY=your_gemini_api_key_here

# Optional: MongoDB for logging
MONGODB_URI=mongodb://localhost:27017
```

### 2. Basic Text Processing (Parallel)

```python
import asyncio
import os
from dotenv import load_dotenv
from gemini_parallel import ParallelExecutor

load_dotenv()

async def main():
    # Initialize executor
    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=10,  # Process 10 requests at a time
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    # Your prompts
    prompts = [
        "Explain AI in one sentence",
        "What is machine learning?",
        "Define deep learning"
    ]

    # Run parallel processing
    results = await executor.run_parallel(
        items=prompts,
        mode="text"
    )

    # Process results
    for result in results:
        if result['status'] == 'success':
            print(f"✓ {result['response']}")
        else:
            print(f"✗ Error: {result['error']}")

asyncio.run(main())
```

### 3. Structured Output with Pydantic

```python
import asyncio
import json
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List
from gemini_parallel import ParallelExecutor

load_dotenv()

# Define your Pydantic model
class SentimentAnalysis(BaseModel):
    text: str = Field(description="The original text")
    sentiment: str = Field(description="positive, negative, or neutral")
    confidence: float = Field(description="Confidence score 0.0-1.0", ge=0.0, le=1.0)
    emotions: List[str] = Field(description="Detected emotions")

async def main():
    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=5,
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    # Texts to analyze
    texts = [
        "I love this product!",
        "Terrible experience, very disappointed",
        "It's okay, nothing special"
    ]

    # Create prompts
    prompts = [
        f"Analyze sentiment of: '{text}'"
        for text in texts
    ]

    # Run with structured output - pass Pydantic model directly
    results = await executor.run_parallel(
        items=prompts,
        mode="structured",
        response_schema=SentimentAnalysis  # Pass Pydantic model class
    )

    # Parse JSON responses
    for result in results:
        if result['status'] == 'success':
            data = json.loads(result['response'])
            analysis = SentimentAnalysis(**data)  # Validate with Pydantic
            print(f"Sentiment: {analysis.sentiment} (confidence: {analysis.confidence})")

asyncio.run(main())
```

**Key Point**: Pass the Pydantic model **class** (not an instance) to `response_schema`. The executor automatically converts it to the Gemini API schema format.

### 4. Multimodal with Images

```python
import asyncio
import os
from gemini_parallel import ParallelExecutor, ContentBuilder

async def main():
    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    # Create content with images
    contents = [
        ContentBuilder.with_image("photo1.jpg", "Describe this image"),
        ContentBuilder.with_image("photo2.jpg", "What's in this photo?"),
        ContentBuilder.with_images(["img1.jpg", "img2.jpg"], "Compare these images")
    ]

    # Run multimodal processing
    results = await executor.run_parallel(
        items=contents,
        mode="multimodal"
    )

    for result in results:
        print(f"Status: {result['status']}")
        if result['status'] == 'success':
            print(f"Response: {result['response']}")

asyncio.run(main())
```

## Configuration Options

### ParallelExecutor Parameters

```python
executor = ParallelExecutor(
    model="gemini-2.0-flash",      # Gemini model to use
    max_concurrent=50,              # Max concurrent requests
    request_delay=0.02,             # Delay between requests (seconds)
    max_retries=3,                  # Max retry attempts
    mongodb_uri=None,               # MongoDB URI (optional)
    api_key=None                    # Gemini API key (or use env var)
)
```

### Rate Limiting Guidelines

Choose settings based on your Gemini API tier:

| Tier | max_concurrent | request_delay | Target RPM |
|------|----------------|---------------|------------|
| **Free** | 2-5 | 1.0 | 2-5 |
| **Paid Tier 1** | 50 | 0.02 | ~3000 |
| **Paid Tier 2** | 100 | 0.01 | ~6000 |

**Example for Free Tier:**
```python
executor = ParallelExecutor(
    max_concurrent=2,
    request_delay=1.0
)
```

**Example for Paid Tier 1:**
```python
executor = ParallelExecutor(
    max_concurrent=50,
    request_delay=0.02
)
```

## Processing Modes

### 1. Text Mode
Simple text-to-text generation:
```python
results = await executor.run_parallel(
    items=["prompt1", "prompt2"],
    mode="text"
)
```

### 2. Multimodal Mode
Process images with text:
```python
from gemini_parallel import ContentBuilder

contents = [
    ContentBuilder.with_image("image.jpg", "Describe this"),
    ContentBuilder.with_pil_image(pil_image, "What is this?")
]

results = await executor.run_parallel(
    items=contents,
    mode="multimodal"
)
```

### 3. Structured Mode
Get structured JSON output using Pydantic models:
```python
from pydantic import BaseModel

class MyOutput(BaseModel):
    field1: str
    field2: int

results = await executor.run_parallel(
    items=prompts,
    mode="structured",
    response_schema=MyOutput  # Pydantic model class
)
```

## MongoDB Logging

When `mongodb_uri` is provided, each API call is logged with this structure:

```json
{
  "_id": ObjectId,
  "session_id": "uuid-string",
  "request_id": "req_0",
  "status": "success",
  "prompt": "...",
  "response": "...",
  "error": null,
  "duration_ms": 1234.5,
  "timestamp": ISODate,
  "model": "gemini-2.0-flash",
  "mode": "text",
  "tokens_input": 100,
  "tokens_output": 200
}
```

### Query Session Statistics

```python
# Get statistics for the current session
stats = await executor.get_session_stats()
print(f"Total calls: {stats['total_calls']}")
print(f"Success rate: {stats['successful_calls']}/{stats['total_calls']}")
print(f"Average duration: {stats['avg_duration']:.1f}ms")

# Get all calls for the session
calls = await executor.get_session_calls()
for call in calls:
    print(f"{call['request_id']}: {call['status']} - {call['duration_ms']}ms")
```

## Examples

The `examples/` directory contains comprehensive demonstrations:

### Run Basic Text Processing
```bash
python examples/basic_parallel.py
```
Shows basic parallel text processing with progress tracking.

### Run Structured Output Example
```bash
python examples/structured_output.py
```
Comprehensive demonstration of:
- Defining Pydantic models with Field descriptions
- Sentiment analysis with structured output
- Product review extraction
- Entity extraction from calendar events
- Parsing and validating JSON responses

### Run Parallel Performance Demo
```bash
python examples/parallel_demo.py
```
Performance comparison showing:
- Sequential vs parallel processing
- Impact of concurrency settings
- Large batch processing (100+ requests)
- Throughput measurements

### Run Multimodal Example
```bash
python examples/with_images.py
```
Shows how to process images with prompts.

## Common Patterns

### Pattern 1: Batch Processing with Error Handling

```python
async def process_batch(texts):
    executor = ParallelExecutor(max_concurrent=10)

    results = await executor.run_parallel(items=texts, mode="text")

    successful = []
    failed = []

    for i, result in enumerate(results):
        if result['status'] == 'success':
            successful.append(result['response'])
        else:
            failed.append((i, result['error']))

    print(f"Success: {len(successful)}, Failed: {len(failed)}")
    return successful, failed
```

### Pattern 2: Structured Extraction at Scale

```python
from pydantic import BaseModel
from typing import List

class ExtractedData(BaseModel):
    entities: List[str]
    category: str
    confidence: float

async def extract_at_scale(documents):
    executor = ParallelExecutor(
        max_concurrent=50,
        request_delay=0.02
    )

    prompts = [f"Extract entities from: {doc}" for doc in documents]

    results = await executor.run_parallel(
        items=prompts,
        mode="structured",
        response_schema=ExtractedData
    )

    # Parse all results
    extracted = []
    for result in results:
        if result['status'] == 'success':
            data = json.loads(result['response'])
            extracted.append(ExtractedData(**data))

    return extracted
```

### Pattern 3: Progressive Processing with Logging

```python
async def progressive_analysis(items_batches):
    """Process multiple batches and track progress in MongoDB."""
    executor = ParallelExecutor(
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    all_results = []

    for i, batch in enumerate(items_batches):
        print(f"Processing batch {i+1}/{len(items_batches)}")

        results = await executor.run_parallel(
            items=batch,
            mode="text"
        )

        all_results.extend(results)

        # Check MongoDB for statistics after each batch
        stats = await executor.get_session_stats()
        print(f"Session stats: {stats}")

    return all_results
```

## Advanced Usage

### Custom Schema (Without Pydantic)

If you need fine-grained control, you can pass a `genai.types.Schema` directly:

```python
from google.genai import types

# Define schema manually
custom_schema = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "name": types.Schema(type=types.Type.STRING),
        "age": types.Schema(type=types.Type.INTEGER),
    },
    required=["name", "age"]
)

results = await executor.run_parallel(
    items=prompts,
    mode="structured",
    response_schema=custom_schema  # Pass genai schema directly
)
```

### Convert Pydantic to Gemini Schema Manually

```python
from gemini_parallel import pydantic_to_genai_schema

class MyModel(BaseModel):
    field1: str
    field2: int

# Convert manually if needed
schema = pydantic_to_genai_schema(MyModel)
# Now you can inspect or modify the schema before using it
```

## Error Handling

The package includes robust error handling:

- **Automatic retries** with exponential backoff (configurable via `max_retries`)
- **Rate limiting** to avoid API quota errors (configurable via `request_delay`)
- **Individual call logging** for debugging
- **Graceful failure** handling - failed calls don't stop the entire batch

Each result dict includes:
```python
{
    "request_id": "req_0",
    "status": "success" | "failed",
    "response": "...",      # Only on success
    "error": "...",         # Only on failure
    "duration_ms": 1234.5,
    "usage": {...}          # Token usage metadata
}
```

## Performance Tips

1. **Start Conservative**: Begin with low `max_concurrent` and gradually increase
2. **Monitor Logs**: Use MongoDB logging to track performance and errors
3. **Batch Wisely**: Group similar requests together for better rate limiting
4. **Handle Failures**: Always check `result['status']` before processing
5. **Tune Delay**: Adjust `request_delay` based on your observed rate limits

## Troubleshooting

### Rate Limit Errors
- Reduce `max_concurrent`
- Increase `request_delay`
- Check your API tier limits

### JSON Parsing Errors (Structured Mode)
- Ensure your Pydantic model is well-defined with Field descriptions
- Check that prompts clearly request structured output
- Validate with try/except when parsing JSON responses

### MongoDB Connection Issues
- Verify `MONGODB_URI` is correct
- Ensure MongoDB is running and accessible
- The package works fine without MongoDB (logging is optional)

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## Links

- **GitHub**: https://github.com/miroblog/gemini-parallel
- **PyPI**: https://pypi.org/project/gemini-parallel-mongodb/
- **Issues**: https://github.com/miroblog/gemini-parallel/issues
