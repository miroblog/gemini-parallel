#!/usr/bin/env python3
"""
Parallel processing demonstration - shows the performance benefits of concurrent API calls.

This example clearly demonstrates:
1. Sequential vs Parallel processing comparison
2. How concurrency settings affect performance
3. Real-world performance improvements with parallel execution
"""

import asyncio
import time
import os
from dotenv import load_dotenv
from gemini_parallel import ParallelExecutor

load_dotenv()


async def sequential_processing_demo():
    """Simulate sequential processing for comparison."""
    print("=" * 80)
    print("SEQUENTIAL PROCESSING (Baseline)")
    print("=" * 80)

    prompts = [
        f"Write a one-sentence summary of the number {i}."
        for i in range(10)
    ]

    # Set concurrency to 1 for sequential processing
    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=1,  # Sequential: one at a time
        request_delay=0.0,
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    print(f"\n⏱️  Processing {len(prompts)} prompts sequentially (one at a time)...")

    start_time = time.time()
    results = await executor.run_parallel(
        items=prompts,
        mode="text",
        show_progress=True
    )
    total_time = time.time() - start_time

    successful = sum(1 for r in results if r['status'] == 'success')

    print(f"\n✅ Sequential Processing Complete")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Successful: {successful}/{len(prompts)}")
    print(f"   Average time per request: {total_time / len(prompts):.2f}s")

    return total_time


async def parallel_processing_demo(concurrency: int):
    """Demonstrate parallel processing with specified concurrency."""
    print(f"\n\n{'=' * 80}")
    print(f"PARALLEL PROCESSING (Concurrency: {concurrency})")
    print("=" * 80)

    prompts = [
        f"Write a one-sentence summary of the number {i}."
        for i in range(10)
    ]

    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=concurrency,  # Process multiple requests concurrently
        request_delay=0.02,  # Small delay for rate limiting
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    print(f"\n⚡ Processing {len(prompts)} prompts with {concurrency} concurrent requests...")

    start_time = time.time()
    results = await executor.run_parallel(
        items=prompts,
        mode="text",
        show_progress=True
    )
    total_time = time.time() - start_time

    successful = sum(1 for r in results if r['status'] == 'success')

    print(f"\n✅ Parallel Processing Complete")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Successful: {successful}/{len(prompts)}")
    print(f"   Average time per request: {total_time / len(prompts):.2f}s")

    return total_time


async def large_batch_demo():
    """Demonstrate parallel processing with a large batch."""
    print(f"\n\n{'=' * 80}")
    print("LARGE BATCH PROCESSING (100 requests)")
    print("=" * 80)

    # Generate 100 prompts
    prompts = [
        f"Generate a creative name for a {category} business."
        for category in ["coffee shop", "tech startup", "bakery", "bookstore", "gym"] * 20
    ]

    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=20,  # Higher concurrency for large batches
        request_delay=0.01,
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    print(f"\n🚀 Processing {len(prompts)} prompts with {executor.max_concurrent} concurrent requests...")
    print(f"   This demonstrates the power of parallel processing at scale!")

    start_time = time.time()
    results = await executor.run_parallel(
        items=prompts,
        mode="text",
        show_progress=True
    )
    total_time = time.time() - start_time

    successful = sum(1 for r in results if r['status'] == 'success')
    failed = len(results) - successful

    print(f"\n✅ Large Batch Processing Complete")
    print(f"   Total requests: {len(prompts)}")
    print(f"   Total time: {total_time:.2f}s")
    print(f"   Successful: {successful}")
    print(f"   Failed: {failed}")
    print(f"   Throughput: {len(prompts) / total_time:.1f} requests/second")
    print(f"   Average time per request: {total_time / len(prompts):.3f}s")

    # Show some sample results
    print(f"\n📝 Sample Results:")
    for i in range(min(5, len(results))):
        if results[i]['status'] == 'success':
            response = results[i]['response'][:80] + "..." if len(results[i]['response']) > 80 else results[i]['response']
            print(f"   {i+1}. {response}")


async def main():
    """Run parallel processing demonstrations and comparisons."""

    print("\n🚀 Gemini Parallel - Performance Demonstration")
    print("=" * 80)
    print("\nThis demo shows the performance benefits of parallel API processing.")
    print("We'll compare sequential vs parallel execution to demonstrate the speedup.\n")

    # Run sequential processing
    sequential_time = await sequential_processing_demo()

    # Run parallel processing with different concurrency levels
    parallel_time_5 = await parallel_processing_demo(concurrency=5)
    parallel_time_10 = await parallel_processing_demo(concurrency=10)

    # Performance comparison
    print("\n\n" + "=" * 80)
    print("PERFORMANCE COMPARISON")
    print("=" * 80)
    print(f"Sequential (concurrency=1):  {sequential_time:.2f}s")
    print(f"Parallel (concurrency=5):    {parallel_time_5:.2f}s  ({sequential_time / parallel_time_5:.1f}x faster)")
    print(f"Parallel (concurrency=10):   {parallel_time_10:.2f}s  ({sequential_time / parallel_time_10:.1f}x faster)")

    print(f"\n💡 Key Insight:")
    print(f"   Parallel processing with concurrency=10 is ~{sequential_time / parallel_time_10:.1f}x faster!")
    print(f"   For batch processing, this saves significant time and cost.")

    # Large batch demo
    await large_batch_demo()

    # Final tips
    print("\n\n" + "=" * 80)
    print("OPTIMIZATION TIPS")
    print("=" * 80)
    print("1. Choose max_concurrent based on your API tier:")
    print("   - Free tier: 2-5 concurrent requests")
    print("   - Paid Tier 1: 50 concurrent requests")
    print("   - Paid Tier 2: 100+ concurrent requests")
    print()
    print("2. Set request_delay based on rate limits:")
    print("   - Free tier: 1.0s delay")
    print("   - Paid Tier 1: 0.02s delay (targets ~3000 RPM)")
    print("   - Paid Tier 2: 0.01s delay")
    print()
    print("3. Monitor MongoDB logs to track:")
    print("   - Success/failure rates")
    print("   - Response times")
    print("   - Token usage")
    print()
    print("4. For production use:")
    print("   - Start with conservative settings")
    print("   - Gradually increase concurrency")
    print("   - Monitor for rate limit errors")

    if os.getenv("MONGODB_URI"):
        print("\n" + "=" * 80)
        print("Check MongoDB collection 'gemini_logs.api_calls' for detailed performance logs.")

    print("\n✅ Parallel processing demonstration completed!\n")


if __name__ == "__main__":
    asyncio.run(main())
