"""
Test suite for Sentiment Analysis API
"""

import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


class TestAPIEndpoints:
    """Test API endpoints"""

    def test_root_endpoint(self):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert 'message' in data
        assert 'endpoints' in data

    def test_health_check(self):
        """Test health check"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data['status'] == 'healthy'
        assert 'model_loaded' in data

    def test_model_info(self):
        """Test model info endpoint"""
        response = client.get("/model/info")
        # May be 503 if model not loaded, 200 if loaded
        assert response.status_code in [200, 503]

        if response.status_code == 200:
            data = response.json()
            assert 'device' in data
            assert 'num_labels' in data

    def test_examples_endpoint(self):
        """Test examples endpoint"""
        response = client.get("/examples")
        assert response.status_code == 200
        data = response.json()
        assert 'positive' in data
        assert 'negative' in data


class TestPrediction:
    """Test prediction functionality"""

    def test_predict_positive_text(self):
        """Test prediction with positive text"""
        response = client.post(
            "/predict",
            json={"text": "This is absolutely amazing! I love it!"}
        )

        # May fail if model not loaded
        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        assert 'sentiment' in data
        assert 'confidence' in data
        assert 'probabilities' in data
        assert data['confidence'] > 0 and data['confidence'] <= 1

    def test_predict_negative_text(self):
        """Test prediction with negative text"""
        response = client.post(
            "/predict",
            json={"text": "This is terrible. Worst experience ever."}
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        assert 'sentiment' in data
        assert 'confidence' in data

    def test_predict_empty_text(self):
        """Test prediction with empty text"""
        response = client.post(
            "/predict",
            json={"text": ""}
        )
        assert response.status_code == 422  # Validation error

    def test_predict_whitespace_only(self):
        """Test prediction with whitespace only"""
        response = client.post(
            "/predict",
            json={"text": "   "}
        )
        assert response.status_code == 422  # Validation error

    def test_predict_very_long_text(self):
        """Test prediction with very long text"""
        long_text = "This is a test. " * 1000  # ~16000 chars
        response = client.post(
            "/predict",
            json={"text": long_text}
        )

        # Should either succeed or fail validation
        assert response.status_code in [200, 422, 503]

    def test_predict_special_characters(self):
        """Test prediction with special characters"""
        response = client.post(
            "/predict",
            json={"text": "Great product! 😊 👍 ⭐⭐⭐⭐⭐"}
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200


class TestBatchPrediction:
    """Test batch prediction functionality"""

    def test_batch_predict(self):
        """Test batch prediction"""
        texts = [
            "This is amazing!",
            "This is terrible.",
            "It's okay, nothing special."
        ]

        response = client.post(
            "/predict/batch",
            json={"texts": texts}
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        assert 'results' in data
        assert 'total' in data
        assert len(data['results']) == len(texts)
        assert data['total'] == len(texts)

    def test_batch_predict_empty_list(self):
        """Test batch prediction with empty list"""
        response = client.post(
            "/predict/batch",
            json={"texts": []}
        )
        assert response.status_code == 422  # Validation error

    def test_batch_predict_too_many(self):
        """Test batch prediction with too many texts"""
        texts = ["test text"] * 150  # Over limit
        response = client.post(
            "/predict/batch",
            json={"texts": texts}
        )
        assert response.status_code == 422  # Validation error

    def test_batch_predict_mixed_content(self):
        """Test batch with mixed content"""
        texts = [
            "Great!",
            "Bad.",
            "Okay.",
            "Excellent product! Very satisfied!",
            "Disappointed with quality."
        ]

        response = client.post(
            "/predict/batch",
            json={"texts": texts}
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        assert len(data['results']) == 5


class TestDistribution:
    """Test distribution analysis"""

    def test_analyze_distribution(self):
        """Test distribution analysis"""
        texts = [
            "This is great!",
            "This is terrible.",
            "This is okay.",
            "Amazing product!",
            "Very disappointed."
        ]

        response = client.post(
            "/analyze/distribution",
            json={"texts": texts}
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()
        assert 'total_texts' in data
        assert 'distribution' in data
        assert 'avg_confidence' in data
        assert data['total_texts'] == len(texts)

    def test_distribution_statistics(self):
        """Test distribution statistics are valid"""
        texts = ["Good", "Bad", "Okay"] * 5

        response = client.post(
            "/analyze/distribution",
            json={"texts": texts}
        )

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        data = response.json()

        # Check confidence bounds
        assert 0 <= data['avg_confidence'] <= 1
        assert 0 <= data['min_confidence'] <= 1
        assert 0 <= data['max_confidence'] <= 1

        # Check distribution percentages sum to ~100
        total_percentage = sum(
            stats['percentage']
            for stats in data['distribution'].values()
        )
        assert 99 <= total_percentage <= 101  # Allow small floating point error


class TestInputValidation:
    """Test input validation"""

    def test_missing_text_field(self):
        """Test request without text field"""
        response = client.post("/predict", json={})
        assert response.status_code == 422

    def test_invalid_json(self):
        """Test request with invalid JSON"""
        response = client.post(
            "/predict",
            data="not valid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422

    def test_text_too_long(self):
        """Test text exceeding max length"""
        very_long_text = "x" * 15000  # Over 10000 limit
        response = client.post(
            "/predict",
            json={"text": very_long_text}
        )
        assert response.status_code == 422

    def test_wrong_content_type(self):
        """Test request with wrong content type"""
        response = client.post(
            "/predict",
            data="text=test",
            headers={"Content-Type": "application/x-www-form-urlencoded"}
        )
        # FastAPI should handle this gracefully
        assert response.status_code in [422, 415]


class TestPerformance:
    """Test performance characteristics"""

    def test_single_prediction_speed(self):
        """Test single prediction response time"""
        import time

        start = time.time()
        response = client.post(
            "/predict",
            json={"text": "This is a test message."}
        )
        end = time.time()

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        # Should be reasonably fast
        assert (end - start) < 2.0  # Under 2 seconds

    def test_batch_prediction_speed(self):
        """Test batch prediction response time"""
        import time

        texts = ["Test message"] * 10

        start = time.time()
        response = client.post(
            "/predict/batch",
            json={"texts": texts}
        )
        end = time.time()

        if response.status_code == 503:
            pytest.skip("Model not loaded")

        assert response.status_code == 200
        # Batch should be faster per item
        assert (end - start) < 5.0  # Under 5 seconds for 10 items


class TestErrorHandling:
    """Test error handling"""

    def test_model_not_loaded_handling(self):
        """Test graceful handling when model not loaded"""
        # This test assumes model might not be loaded
        response = client.post(
            "/predict",
            json={"text": "test"}
        )
        # Should either work (200) or return service unavailable (503)
        assert response.status_code in [200, 503]

    def test_malformed_request(self):
        """Test handling of malformed requests"""
        response = client.post(
            "/predict",
            json={"wrong_field": "test"}
        )
        assert response.status_code == 422


# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])