#!/bin/bash

# Sentiment Analysis API - Quick Start Script

set -e

echo "=========================================="
echo "Sentiment Analysis API - Quick Start"
echo "=========================================="
echo

# Colors
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

# Check prerequisites
echo "Checking prerequisites..."

if command -v python3 &> /dev/null; then
    print_success "Python 3 found: $(python3 --version)"
else
    print_error "Python 3 not found. Please install Python 3.10+"
    exit 1
fi

echo

# Main menu
echo "What would you like to do?"
echo "1) Full setup (download data + train model + run API)"
echo "2) Download data only"
echo "3) Train model"
echo "4) Run API"
echo "5) Test API"
echo "6) Docker deployment"
echo "7) Interactive demo"
echo
read -p "Enter choice [1-7]: " choice

case $choice in
    1)
        echo
        echo "=========================================="
        echo "Full Setup"
        echo "=========================================="
        
        # Create virtual environment
        if [ ! -d "venv" ]; then
            print_warning "Creating virtual environment..."
            python3 -m venv venv
            print_success "Virtual environment created"
        fi
        
        source venv/bin/activate
        print_success "Virtual environment activated"
        
        # Install dependencies
        print_warning "Installing dependencies..."
        pip install -q --upgrade pip
        pip install -q -r requirements.txt
        print_success "Dependencies installed"
        
        # Download data
        print_warning "Downloading IMDb dataset..."
        python data_loader.py --dataset imdb
        print_success "Dataset downloaded"
        
        # Train model
        print_warning "Training model (this will take 10-20 minutes)..."
        echo "You can monitor progress or grab a coffee ☕"
        python train.py --dataset imdb --epochs 3 --batch_size 16
        print_success "Model trained!"
        
        # Run API
        print_success "Setup complete!"
        echo
        echo "Starting API server..."
        echo "Visit http://localhost:8000/docs for interactive API"
        echo "Press Ctrl+C to stop"
        echo
        python app.py
        ;;
        
    2)
        echo
        echo "=========================================="
        echo "Download Dataset"
        echo "=========================================="
        
        if [ ! -d "venv" ]; then
            python3 -m venv venv
        fi
        
        source venv/bin/activate
        pip install -q pandas datasets transformers
        
        echo "Choose dataset:"
        echo "1) IMDb (binary sentiment)"
        echo "2) Amazon (binary sentiment)"
        echo "3) Yelp (5-star ratings)"
        read -p "Enter choice [1-3]: " dataset_choice
        
        case $dataset_choice in
            1) dataset="imdb" ;;
            2) dataset="amazon" ;;
            3) dataset="yelp" ;;
            *) dataset="imdb" ;;
        esac
        
        print_warning "Downloading $dataset dataset..."
        python data_loader.py --dataset $dataset
        
        print_success "Dataset downloaded!"
        echo
        echo "Dataset saved to: ./data/"
        ;;
        
    3)
        echo
        echo "=========================================="
        echo "Train Model"
        echo "=========================================="
        
        if [ ! -d "venv" ]; then
            print_error "Virtual environment not found. Run option 1 first."
            exit 1
        fi
        
        if [ ! -d "data" ]; then
            print_error "Dataset not found. Run option 2 first."
            exit 1
        fi
        
        source venv/bin/activate
        
        read -p "Number of epochs (default 3): " epochs
        epochs=${epochs:-3}
        
        read -p "Batch size (default 16): " batch_size
        batch_size=${batch_size:-16}
        
        print_warning "Training model with $epochs epochs, batch size $batch_size..."
        echo "This will take 10-20 minutes on GPU, longer on CPU"
        
        python train.py --dataset imdb --epochs $epochs --batch_size $batch_size
        
        print_success "Training complete!"
        echo "Model saved to: ./models/best_model/"
        ;;
        
    4)
        echo
        echo "=========================================="
        echo "Run API"
        echo "=========================================="
        
        if [ ! -d "models/best_model" ]; then
            print_error "Trained model not found. Run option 3 first."
            exit 1
        fi
        
        if [ ! -d "venv" ]; then
            print_error "Virtual environment not found. Run option 1 first."
            exit 1
        fi
        
        source venv/bin/activate
        
        print_success "Starting API server..."
        echo
        echo "API will be available at:"
        echo "  - Main: http://localhost:8000"
        echo "  - Docs: http://localhost:8000/docs"
        echo "  - Health: http://localhost:8000/health"
        echo
        echo "Press Ctrl+C to stop"
        echo
        
        python app.py
        ;;
        
    5)
        echo
        echo "=========================================="
        echo "Test API"
        echo "=========================================="
        
        if [ ! -d "venv" ]; then
            print_error "Virtual environment not found."
            exit 1
        fi
        
        source venv/bin/activate
        pip install -q pytest httpx
        
        # Start API in background
        print_warning "Starting API..."
        python app.py &
        API_PID=$!
        sleep 10
        
        print_success "API started!"
        echo
        
        print_warning "Running tests..."
        pytest test_api.py -v
        
        # Cleanup
        kill $API_PID 2>/dev/null || true
        
        print_success "Tests complete!"
        ;;
        
    6)
        echo
        echo "=========================================="
        echo "Docker Deployment"
        echo "=========================================="
        
        if ! command -v docker &> /dev/null; then
            print_error "Docker not found. Please install Docker first."
            exit 1
        fi
        
        if [ ! -d "models/best_model" ]; then
            print_error "Trained model not found. Train model first."
            exit 1
        fi
        
        print_warning "Building Docker image..."
        docker build -t sentiment-analyzer:latest .
        print_success "Image built"
        
        # Stop existing container
        docker stop sentiment-analyzer 2>/dev/null || true
        docker rm sentiment-analyzer 2>/dev/null || true
        
        print_warning "Starting container..."
        docker run -d \
            --name sentiment-analyzer \
            -p 8000:8000 \
            -v $(pwd)/models:/app/models:ro \
            sentiment-analyzer:latest
        
        print_success "Container started!"
        
        echo
        echo "Waiting for API to be ready..."
        sleep 15
        
        if curl -s http://localhost:8000/health | grep -q healthy; then
            print_success "API is healthy!"
            echo
            echo "Access at:"
            echo "  - API docs: http://localhost:8000/docs"
            echo "  - Health: http://localhost:8000/health"
            echo
            echo "View logs: docker logs -f sentiment-analyzer"
            echo "Stop: docker stop sentiment-analyzer"
        else
            print_error "API not responding. Check logs: docker logs sentiment-analyzer"
        fi
        ;;
        
    7)
        echo
        echo "=========================================="
        echo "Interactive Demo"
        echo "=========================================="
        
        if [ ! -d "venv" ]; then
            python3 -m venv venv
            source venv/bin/activate
            pip install -q -r requirements.txt
        else
            source venv/bin/activate
        fi
        
        if [ ! -d "models/best_model" ]; then
            print_error "Model not found. Please train model first (option 3)."
            exit 1
        fi
        
        print_success "Starting interactive demo..."
        echo
        
        # Start API in background
        python app.py &
        API_PID=$!
        sleep 10
        
        while true; do
            echo
            echo "Demo Options:"
            echo "1) Analyze custom text"
            echo "2) Try positive example"
            echo "3) Try negative example"
            echo "4) Batch analysis"
            echo "5) Exit"
            echo
            read -p "Choose option: " demo_choice
            
            case $demo_choice in
                1)
                    echo
                    read -p "Enter text to analyze: " custom_text
                    echo
                    curl -s -X POST "http://localhost:8000/predict" \
                        -H "Content-Type: application/json" \
                        -d "{\"text\": \"$custom_text\"}" | python -m json.tool
                    ;;
                2)
                    echo
                    echo "Analyzing: 'This product is absolutely amazing!'"
                    curl -s -X POST "http://localhost:8000/predict" \
                        -H "Content-Type: application/json" \
                        -d '{"text": "This product is absolutely amazing!"}' | python -m json.tool
                    ;;
                3)
                    echo
                    echo "Analyzing: 'Terrible quality, very disappointed.'"
                    curl -s -X POST "http://localhost:8000/predict" \
                        -H "Content-Type: application/json" \
                        -d '{"text": "Terrible quality, very disappointed."}' | python -m json.tool
                    ;;
                4)
                    echo
                    echo "Analyzing batch..."
                    curl -s -X POST "http://localhost:8000/predict/batch" \
                        -H "Content-Type: application/json" \
                        -d '{"texts": ["Great!", "Bad.", "Okay."]}' | python -m json.tool
                    ;;
                5)
                    echo
                    print_warning "Stopping API..."
                    kill $API_PID 2>/dev/null || true
                    print_success "Demo ended"
                    exit 0
                    ;;
                *)
                    print_error "Invalid option"
                    ;;
            esac
        done
        ;;
        
    *)
        print_error "Invalid choice"
        exit 1
        ;;
esac
