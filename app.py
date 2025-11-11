"""
Sentiment Analysis API
FastAPI application for text sentiment classification
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from datetime import datetime
import logging

from model import SentimentAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(
    title="Sentiment Analysis API",
    description="Real-time sentiment analysis using fine-tuned transformers",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global analyzer instance
analyzer = None


# Request/Response models
class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000, description="Text to analyze")

    @validator('text')
    def text_not_empty(cls, v):
        if not v.strip():
            raise ValueError('Text cannot be empty or whitespace only')
        return v.strip()


class BatchTextRequest(BaseModel):
    texts: List[str] = Field(..., min_items=1, max_items=100, description="List of texts to analyze")

    @validator('texts')
    def validate_texts(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')
        # Remove empty strings
        cleaned = [t.strip() for t in v if t.strip()]
        if not cleaned:
            raise ValueError('All texts are empty')
        if len(cleaned) > 100:
            raise ValueError('Maximum 100 texts allowed per request')
        return cleaned


class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]
    timestamp: str


class BatchSentimentResponse(BaseModel):
    results: List[SentimentResponse]
    total: int
    timestamp: str


class DistributionResponse(BaseModel):
    total_texts: int
    distribution: Dict[str, Dict[str, float]]
    avg_confidence: float
    min_confidence: float
    max_confidence: float
    timestamp: str


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    global analyzer

    logger.info("Loading sentiment analysis model...")

    try:
        analyzer = SentimentAnalyzer(model_path='./models/best_model')
        logger.info("✓ Model loaded successfully!")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        logger.warning("API will start but predictions will fail until model is available")


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Sentiment Analysis API",
        "version": "1.0.0",
        "description": "Real-time text sentiment classification",
        "model": "DistilBERT fine-tuned on sentiment data",
        "endpoints": {
            "POST /predict": "Analyze sentiment of a single text",
            "POST /predict/batch": "Analyze sentiment of multiple texts",
            "POST /analyze/distribution": "Get sentiment distribution statistics",
            "GET /health": "Health check",
            "GET /model/info": "Model information"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": analyzer is not None,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model/info")
async def model_info():
    """Get model information"""
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    info = {
        "model_path": str(analyzer.model_path),
        "device": str(analyzer.device),
        "num_labels": analyzer.model.config.num_labels,
        "label_names": analyzer.label_names,
        "max_sequence_length": 512
    }

    if hasattr(analyzer, 'training_info') and analyzer.training_info:
        info.update({
            "training_info": analyzer.training_info
        })

    return info


@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: TextRequest):
    """
    Predict sentiment for a single text

    - **text**: Text to analyze (1-10000 characters)

    Returns sentiment label, confidence, and probabilities for all classes
    """
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        logger.info(f"Analyzing text: {request.text[:50]}...")

        result = analyzer.predict(request.text, return_probs=True)

        response = SentimentResponse(
            text=result['text'],
            sentiment=result['label_name'],
            confidence=result['confidence'],
            probabilities=result['probabilities'],
            timestamp=datetime.now().isoformat()
        )

        logger.info(f"Prediction: {result['label_name']} ({result['confidence']:.2%})")

        return response

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchSentimentResponse)
async def predict_sentiment_batch(request: BatchTextRequest):
    """
    Predict sentiment for multiple texts

    - **texts**: List of texts to analyze (max 100)

    Returns sentiment predictions for all texts
    """
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        logger.info(f"Analyzing {len(request.texts)} texts...")

        results = analyzer.predict_batch(request.texts)

        responses = [
            SentimentResponse(
                text=r['text'],
                sentiment=r['label_name'],
                confidence=r['confidence'],
                probabilities=r['probabilities'],
                timestamp=datetime.now().isoformat()
            )
            for r in results
        ]

        logger.info(f"Batch prediction complete: {len(responses)} texts")

        return BatchSentimentResponse(
            results=responses,
            total=len(responses),
            timestamp=datetime.now().isoformat()
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/analyze/distribution", response_model=DistributionResponse)
async def analyze_distribution(request: BatchTextRequest):
    """
    Analyze sentiment distribution across multiple texts

    - **texts**: List of texts to analyze (max 100)

    Returns distribution statistics and sentiment breakdown
    """
    if analyzer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        logger.info(f"Analyzing distribution for {len(request.texts)} texts...")

        distribution = analyzer.analyze_sentiment_distribution(request.texts)

        response = DistributionResponse(
            total_texts=distribution['total_texts'],
            distribution=distribution['distribution'],
            avg_confidence=distribution['avg_confidence'],
            min_confidence=distribution['min_confidence'],
            max_confidence=distribution['max_confidence'],
            timestamp=datetime.now().isoformat()
        )

        logger.info("Distribution analysis complete")

        return response

    except Exception as e:
        logger.error(f"Distribution analysis error: {e}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@app.get("/examples")
async def get_examples():
    """Get example texts for testing"""
    return {
        "positive": [
            "This product is absolutely amazing! Highly recommend!",
            "Best purchase I've ever made. Five stars!",
            "Excellent service and quality. Very satisfied!",
            "Love it! Exceeded all my expectations."
        ],
        "negative": [
            "Terrible product. Complete waste of money.",
            "Worst experience ever. Do not buy!",
            "Very disappointed with the quality.",
            "Poor customer service. Would not recommend."
        ],
        "neutral": [
            "It's okay. Nothing special but does the job.",
            "Average product. Met basic expectations.",
            "Not bad, not great. Just fine.",
            "Standard quality. What you'd expect."
        ]
    }


# Error handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    return HTTPException(status_code=400, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)