#!/usr/bin/env python3
"""
Comprehensive structured output example using Pydantic models.

This example demonstrates:
1. How to define Pydantic models for structured output
2. How to use them with ParallelExecutor
3. How to parse and validate the JSON responses
4. Parallel processing with structured output
"""

import asyncio
import json
import os
from typing import List
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from gemini_parallel import ParallelExecutor

# Load environment variables
load_dotenv()


# ============================================================================
# Define Pydantic Models for Structured Output
# ============================================================================

class SentimentAnalysis(BaseModel):
    """Structured output for sentiment analysis."""
    text: str = Field(description="The original text being analyzed")
    sentiment: str = Field(description="Overall sentiment: positive, negative, or neutral")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0", ge=0.0, le=1.0)
    emotions: List[str] = Field(description="List of detected emotions")
    summary: str = Field(description="Brief summary of the sentiment analysis")


class ProductReview(BaseModel):
    """Structured output for product review analysis."""
    review_text: str = Field(description="The original review text")
    rating: int = Field(description="Inferred rating from 1-5 stars", ge=1, le=5)
    pros: List[str] = Field(description="List of positive aspects mentioned")
    cons: List[str] = Field(description="List of negative aspects mentioned")
    recommendation: str = Field(description="Whether the reviewer recommends this product")
    category: str = Field(description="Product category inferred from the review")


class PersonExtraction(BaseModel):
    """Structured output for extracting people from text."""
    is_business_meeting: bool = Field(description="Whether this is a business meeting")
    people_names: List[str] = Field(description="List of person names extracted from text")
    organization_names: List[str] = Field(description="List of organization names mentioned")
    meeting_topic: str = Field(description="Brief description of the meeting topic")


# ============================================================================
# Example 1: Sentiment Analysis with Structured Output
# ============================================================================

async def sentiment_analysis_example():
    """
    Demonstrates structured sentiment analysis using Pydantic models.

    Key points:
    - Define a Pydantic model with Field descriptions
    - Pass the model class (not instance) to response_schema
    - The executor automatically converts it to genai.types.Schema
    - Results come back as JSON strings that can be parsed and validated
    """
    print("=" * 80)
    print("EXAMPLE 1: Sentiment Analysis with Structured Output")
    print("=" * 80)

    # Sample texts to analyze
    texts = [
        "I absolutely love this product! It exceeded all my expectations and the quality is outstanding.",
        "This is the worst purchase I've made. It broke after one day and customer service was unhelpful.",
        "It's okay. Does what it says but nothing special. Average quality for the price.",
        "Fantastic! Best investment I've made this year. Highly recommended to everyone!",
        "Disappointing. Expected much better based on the reviews. Returning it tomorrow.",
    ]

    # Initialize executor
    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=5,  # Process 5 at a time
        request_delay=0.02,  # 20ms between requests
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    # Create prompts that ask for sentiment analysis
    prompts = [
        f"Analyze the sentiment of this text and provide structured output: '{text}'"
        for text in texts
    ]

    print(f"\n📊 Processing {len(prompts)} texts with structured output...")

    # Run parallel processing with Pydantic model
    results = await executor.run_parallel(
        items=prompts,
        mode="structured",
        response_schema=SentimentAnalysis,  # Pass Pydantic model class directly
        show_progress=True
    )

    # Parse and display results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    for i, result in enumerate(results):
        print(f"\n📝 Analysis {i+1}:")
        print(f"   Original: {texts[i][:60]}...")
        print(f"   Status: {result['status']}")

        if result['status'] == 'success':
            try:
                # Parse JSON response into Pydantic model for validation
                analysis_data = json.loads(result['response'])
                analysis = SentimentAnalysis(**analysis_data)

                # Now we have a validated Pydantic object
                print(f"   ✓ Sentiment: {analysis.sentiment}")
                print(f"   ✓ Confidence: {analysis.confidence:.2f}")
                print(f"   ✓ Emotions: {', '.join(analysis.emotions)}")
                print(f"   ✓ Summary: {analysis.summary}")
                print(f"   ⏱ Duration: {result['duration_ms']:.0f}ms")

            except json.JSONDecodeError as e:
                print(f"   ✗ JSON parsing error: {e}")
            except Exception as e:
                print(f"   ✗ Validation error: {e}")
        else:
            print(f"   ✗ Error: {result.get('error', 'Unknown error')}")

    return executor.session_id


# ============================================================================
# Example 2: Product Review Analysis (Parallel Processing Demo)
# ============================================================================

async def product_review_example():
    """
    Demonstrates parallel processing of product reviews with structured output.

    Key points:
    - Shows how parallel processing speeds up bulk operations
    - Demonstrates complex Pydantic models with multiple fields
    - Shows how to extract structured data from unstructured reviews
    """
    print("\n\n" + "=" * 80)
    print("EXAMPLE 2: Product Review Analysis (Parallel Processing)")
    print("=" * 80)

    # Sample product reviews
    reviews = [
        "This laptop is incredible! The screen is gorgeous, battery lasts forever, and it's super fast. Only complaint is it's a bit heavy for travel.",
        "Coffee maker stopped working after 2 months. Cheap plastic construction and terrible customer service. Save your money.",
        "Decent headphones for the price. Sound quality is good but the build feels cheap. Comfortable for 1-2 hour sessions.",
        "Best smartphone I've ever owned! Amazing camera, all-day battery, beautiful OLED screen. Worth every penny!",
        "Running shoes are comfortable but started falling apart after 50 miles. Expected better durability for the price.",
        "Smart watch has great features and looks nice, but the battery life is disappointing. Needs charging every day.",
        "Absolutely love this air purifier! Quiet operation, effective at removing odors, and the app is user-friendly.",
        "Wireless earbuds have excellent sound and good noise cancellation, but they don't fit my ears well. Kept falling out during workouts.",
    ]

    # Initialize executor with higher concurrency for parallel demo
    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=8,  # Process 8 reviews concurrently
        request_delay=0.01,  # 10ms delay for faster processing
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    # Create analysis prompts
    prompts = [
        f"Analyze this product review and extract structured information: '{review}'"
        for review in reviews
    ]

    print(f"\n📊 Processing {len(reviews)} reviews in parallel...")
    print(f"   Concurrency: {executor.max_concurrent} simultaneous requests")
    print(f"   Expected speedup: ~{min(executor.max_concurrent, len(reviews))}x faster than sequential")

    # Run parallel processing
    results = await executor.run_parallel(
        items=prompts,
        mode="structured",
        response_schema=ProductReview,
        show_progress=True
    )

    # Analyze and display results
    print("\n" + "=" * 80)
    print("PARALLEL PROCESSING RESULTS")
    print("=" * 80)

    successful_analyses = []

    for i, result in enumerate(results):
        if result['status'] == 'success':
            try:
                review_data = json.loads(result['response'])
                review_obj = ProductReview(**review_data)
                successful_analyses.append(review_obj)

                print(f"\n📦 Review {i+1}: {review_obj.category}")
                print(f"   ⭐ Rating: {'★' * review_obj.rating}{'☆' * (5 - review_obj.rating)} ({review_obj.rating}/5)")
                print(f"   👍 Pros: {', '.join(review_obj.pros[:2])}{'...' if len(review_obj.pros) > 2 else ''}")
                print(f"   👎 Cons: {', '.join(review_obj.cons[:2]) if review_obj.cons else 'None mentioned'}{'...' if len(review_obj.cons) > 2 else ''}")
                print(f"   💡 Recommendation: {review_obj.recommendation}")

            except Exception as e:
                print(f"\n✗ Review {i+1}: Error parsing - {e}")
        else:
            print(f"\n✗ Review {i+1}: API error - {result.get('error', 'Unknown')}")

    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"   Total reviews processed: {len(results)}")
    print(f"   Successful: {len(successful_analyses)}")
    print(f"   Failed: {len(results) - len(successful_analyses)}")

    if successful_analyses:
        avg_rating = sum(r.rating for r in successful_analyses) / len(successful_analyses)
        print(f"   Average rating: {avg_rating:.1f}/5.0 stars")

    return executor.session_id


# ============================================================================
# Example 3: Complex Extraction (Business Meeting Analysis)
# ============================================================================

async def meeting_extraction_example():
    """
    Demonstrates complex information extraction with structured output.

    Key points:
    - Extract multiple types of entities (people, organizations)
    - Boolean classification (is_business_meeting)
    - Shows how structured output makes entity extraction reliable
    """
    print("\n\n" + "=" * 80)
    print("EXAMPLE 3: Meeting Information Extraction")
    print("=" * 80)

    # Sample calendar events (mix of business and personal)
    events = [
        {"summary": "Meeting with Sarah Johnson from TechCorp", "description": "Discuss Q4 partnership opportunities"},
        {"summary": "Coffee with Mike", "description": "Catch up at Starbucks"},
        {"summary": "Board Meeting", "description": "John Smith, Mary Lee, and Robert Chen will present annual results"},
        {"summary": "Dentist Appointment", "description": "Regular checkup at 2pm"},
        {"summary": "Interview with Jane Doe", "description": "Software Engineer position at StartupXYZ"},
    ]

    executor = ParallelExecutor(
        model="gemini-2.0-flash",
        max_concurrent=5,
        mongodb_uri=os.getenv("MONGODB_URI")
    )

    # Create prompts for extraction
    prompts = [
        f"Analyze this calendar event and extract information:\nSummary: {e['summary']}\nDescription: {e['description']}"
        for e in events
    ]

    print(f"\n📊 Extracting information from {len(events)} calendar events...")

    results = await executor.run_parallel(
        items=prompts,
        mode="structured",
        response_schema=PersonExtraction,
        show_progress=True
    )

    # Display extraction results
    print("\n" + "=" * 80)
    print("EXTRACTION RESULTS")
    print("=" * 80)

    for i, result in enumerate(results):
        if result['status'] == 'success':
            try:
                data = json.loads(result['response'])
                extraction = PersonExtraction(**data)

                print(f"\n📅 Event {i+1}: {events[i]['summary']}")
                print(f"   Type: {'💼 Business Meeting' if extraction.is_business_meeting else '🏠 Personal Event'}")
                print(f"   Topic: {extraction.meeting_topic}")

                if extraction.people_names:
                    print(f"   👥 People: {', '.join(extraction.people_names)}")

                if extraction.organization_names:
                    print(f"   🏢 Organizations: {', '.join(extraction.organization_names)}")

            except Exception as e:
                print(f"\n✗ Event {i+1}: Error - {e}")


# ============================================================================
# Main Function
# ============================================================================

async def main():
    """Run all structured output examples."""

    print("\n🚀 Gemini Parallel - Structured Output Examples")
    print("=" * 80)
    print("\nThis demo shows how to use Pydantic models for structured output")
    print("with parallel processing for maximum performance.\n")

    # Run all examples
    session_id_1 = await sentiment_analysis_example()
    session_id_2 = await product_review_example()
    await meeting_extraction_example()

    # MongoDB information
    if os.getenv("MONGODB_URI"):
        print("\n\n" + "=" * 80)
        print("MONGODB LOGGING")
        print("=" * 80)
        print(f"All API calls are logged to MongoDB collection: 'gemini_logs.api_calls'")
        print(f"\nSession IDs created:")
        if session_id_1:
            print(f"  - Sentiment Analysis: {session_id_1}")
        if session_id_2:
            print(f"  - Product Reviews: {session_id_2}")
        print("\nQuery MongoDB to see detailed logs with request/response data.")

    print("\n✅ All examples completed!\n")


if __name__ == "__main__":
    asyncio.run(main())
