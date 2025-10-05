# Caption Clash Training API

A Python-based OCR and language detection service that processes screenshots from the Caption Clash application. The service uses advanced computer vision and natural language processing techniques to extract text from images and identify the language of the content.

## Overview

This project provides an automated pipeline for analyzing screenshots stored in a PostgreSQL database. It performs optical character recognition on images retrieved via their URLs, extracts any visible text, and determines the language with confidence scoring. The system is designed to handle multiple scripts including Latin, Cyrillic, Chinese characters, and Devanagari.

The service runs as a FastAPI application and can be deployed using Docker with GPU acceleration support for improved processing performance.

## Features

- **Multi-language OCR**: Extracts text from images using EasyOCR with support for multiple language groups
- **Language Detection**: Identifies the language of extracted text with confidence scores
- **Batch Processing**: Processes multiple screenshots from the database in batches
- **GPU Acceleration**: Leverages CUDA-enabled GPUs for faster image processing
- **RESTful API**: Provides HTTP endpoints for language detection and batch operations
- **Database Integration**: Directly connects to PostgreSQL to fetch and update screenshot records
- **Error Handling**: Robust error management with logging and retry mechanisms

## Supported Languages

The system currently supports the following languages:

- English (en)
- German (de)
- French (fr)
- Spanish (es)
- Turkish (tr)
- Russian (ru)
- Hindi (hi)
- Chinese Simplified (zh)

These languages cover multiple writing systems including Latin, Cyrillic, Chinese characters, and Devanagari scripts.

## Models Used

### EasyOCR
EasyOCR is the primary optical character recognition engine used in this project. It provides deep learning-based text detection and recognition capabilities. The system initializes separate readers for different script families to optimize accuracy:

- **Latin Script Reader**: Handles English, German, French, Spanish, and Turkish
- **Cyrillic Script Reader**: Processes Russian text
- **Chinese Script Reader**: Recognizes simplified Chinese characters
- **Devanagari Script Reader**: Extracts Hindi text

EasyOCR uses CRAFT (Character Region Awareness for Text detection) for text detection and CRNN (Convolutional Recurrent Neural Network) for text recognition. Models are downloaded automatically on first run and cached locally.

### langid
The language identification library langid is used for detecting the language of extracted text. It uses a naive Bayes classifier trained on a large corpus of text data across multiple languages. The system configures langid to focus on the eight supported languages for improved accuracy and performance.

### PyTorch
PyTorch serves as the deep learning framework underlying both EasyOCR and the image preprocessing pipeline. The system utilizes PyTorch's CUDA integration to enable GPU acceleration when available, significantly reducing processing time for large batches of images.

### OpenCV
OpenCV handles image preprocessing tasks including:
- Grayscale conversion
- Contrast enhancement using CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Noise reduction through fast non-local means denoising
- Adaptive thresholding for binary image generation
- GPU-accelerated processing when CUDA is available

The preprocessing pipeline optimizes images for OCR by enhancing text visibility and reducing background noise.

## Architecture

The system consists of three main components:

1. **FastAPI Application** (`src/main.py`): Provides HTTP endpoints for image processing and handles request routing
2. **Database Layer** (`src/database.py`): Manages PostgreSQL connections and screenshot record operations
3. **Processing Scripts** (`scripts/process_screenshots.py`): Batch processing utilities for handling large volumes of screenshots

The application uses an asynchronous architecture to handle multiple requests concurrently and includes proper connection pooling for database operations.

## Prerequisites

- Docker and Docker Compose
- NVIDIA GPU with CUDA support (optional but recommended for better performance)
- PostgreSQL database with Screenshot table
- At least 16GB RAM
- 10GB free disk space for model storage

## Environment Variables

Create a `.env` file in the project root by copying the example file:

```bash
cp .env.example .env
```

Then edit the `.env` file with your actual credentials:

```env
DATABASE_URL=postgresql://user:password@host:port/database
PYTHONUNBUFFERED=1
NVIDIA_VISIBLE_DEVICES=all
CUDA_VISIBLE_DEVICES=0
GPU_MEMORY_FRACTION=0.8

# For local PostgreSQL service (if using the db service in docker-compose)
POSTGRES_USER=your_username
POSTGRES_PASSWORD=your_password
POSTGRES_DB=your_database
```

Replace the database connection string with your actual PostgreSQL credentials.

**Important:** Never commit the `.env` file to version control. It's already included in `.gitignore`.

## Running with Docker

### Build the Docker Image

```bash
docker-compose build
```

This command builds the Docker image with all necessary dependencies including PyTorch with CUDA support, EasyOCR, and other required libraries. The build process also pre-downloads all language models to avoid delays during runtime.

### Start the Service

```bash
docker-compose up
```

The API will be available at `http://localhost:8000`. Add the `-d` flag to run in detached mode.

### Stop the Service

```bash
docker-compose down
```

### View Logs

```bash
docker-compose logs -f api
```

## API Endpoints

### Health Check

```
GET /health
```

Returns the service health status including database connectivity and GPU availability.

Response example:
```json
{
  "status": "healthy",
  "database": {
    "connected": true,
    "version": "PostgreSQL 13.x"
  },
  "gpu": {
    "cuda_available": true,
    "gpu_device": "NVIDIA GeForce RTX 3080",
    "gpu_count": 1
  }
}
```

### Detect Language from URL

```
POST /detect-language
Content-Type: application/json

{
  "url": "https://example.com/screenshot.png"
}
```

Processes a single image from the provided URL and returns language detection results.

Response example:
```json
{
  "language": "en",
  "confidence": 0.92,
  "has_text": true,
  "text": "Sample extracted text",
  "ocr_confidence": 0.88,
  "word_count": 3
}
```

### Process Screenshot by ID

```
POST /process-screenshot/{screenshot_id}
```

Fetches a screenshot from the database by ID, processes it, and updates the database with results.

### Batch Process Screenshots

```
POST /batch-process?batch_size=10
```

Processes unprocessed screenshots from the database in batches. The batch_size parameter controls how many screenshots to process in one request (default: 10).

## Database Schema

The application expects a Screenshot table with the following structure:

```sql
CREATE TABLE "Screenshot" (
  id VARCHAR PRIMARY KEY,
  url VARCHAR NOT NULL,
  language_code VARCHAR(10),
  language_confidence FLOAT,
  last_language_check TIMESTAMP,
  is_processed BOOLEAN DEFAULT FALSE,
  processing_error TEXT
);
```

The service updates the language-related fields after processing each screenshot.

## Processing Script

For batch processing of existing screenshots, use the provided script:

```bash
docker-compose exec api python scripts/process_screenshots.py
```

This script processes all unprocessed screenshots in the database with configurable batch sizes. It logs progress to both console and a log file for monitoring.

## Performance Considerations

- **GPU Acceleration**: When running with NVIDIA GPU support, processing time is reduced by approximately 60-70%
- **Batch Processing**: Processing in batches is more efficient than individual requests
- **Image Preprocessing**: The system applies multiple preprocessing steps which add overhead but significantly improve OCR accuracy
- **Network Latency**: Processing time includes image download time, which varies based on network conditions

Expected processing times:
- Single image with GPU: 1-2 seconds
- Single image without GPU: 3-5 seconds
- Batch of 100 images with GPU: 2-3 minutes

## Troubleshooting

### CUDA Not Available

If you see warnings about CUDA not being available despite having an NVIDIA GPU:

1. Ensure NVIDIA Docker runtime is installed
2. Verify the GPU is exposed to Docker in `docker-compose.yml`
3. Check that CUDA drivers match the PyTorch CUDA version

### Database Connection Errors

If the service cannot connect to the database:

1. Verify the DATABASE_URL in your `.env` file is set correctly
2. Check that the database server is accessible from the Docker container
3. Ensure the Screenshot table exists with the correct schema
4. Make sure the `.env` file is in the project root directory

### Out of Memory Errors

If you encounter OOM errors during processing:

1. Reduce the batch size in batch processing requests
2. Lower the GPU_MEMORY_FRACTION in `docker-compose.yml`
3. Ensure sufficient system RAM is available

### Model Download Issues

If EasyOCR fails to download models:

1. Check internet connectivity
2. Ensure sufficient disk space in the models directory
3. Try manually downloading models and placing them in `.model-cache/`

## Development

For development purposes, the Docker Compose configuration includes volume mounts for live code reloading:

```bash
docker-compose up --build
```

Any changes to Python files in the `src/` directory will trigger an automatic reload of the FastAPI application.

## License

This project is part of the Caption Clash application. For licensing information, please refer to the main project repository.

## Contributing

When contributing to this project, please ensure:

- All new features include appropriate error handling
- Database operations use proper transaction management
- API endpoints include request validation
- Code follows PEP 8 style guidelines
- Processing logs include sufficient detail for debugging

## Support

For issues or questions related to this service, please refer to the main Caption Clash project documentation or contact the development team.
