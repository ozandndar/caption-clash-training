from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
import easyocr
import numpy as np
import cv2
import io
import httpx
import asyncio
import logging
from typing import Optional, Dict, List, Tuple
from PIL import Image
import langid
from .database import (
    update_screenshot_language, 
    get_unprocessed_screenshots, 
    test_db_connection, 
    init_db, 
    Screenshot,
    SessionLocal
)
import torch
from datetime import datetime
from urllib.parse import quote

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Verify CUDA is available
if not torch.cuda.is_available():
    logger.warning("CUDA is not available - GPU acceleration will not be used!")
else:
    logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")

class ImageRequest(BaseModel):
    url: HttpUrl

class LanguageDetector:
    def __init__(self):
        """Initialize readers for different script groups."""
        # Configure langid with our supported languages
        langid.set_languages(['en', 'de', 'fr', 'es', 'tr', 'ru', 'hi', 'zh'])
        
        # Initialize readers with language groups
        self.readers = {
            'latin': self._create_reader(['en', 'de', 'fr', 'es', 'tr']),
            'cyrillic': self._create_reader(['ru']),
            'chinese': self._create_reader(['ch_sim']),
            'devanagari': self._create_reader(['hi'])
        }

    def _create_reader(self, languages: List[str]) -> easyocr.Reader:
        """Create an EasyOCR reader with specified languages."""
        try:
            return easyocr.Reader(
                languages,
                gpu=True,
                model_storage_directory='./models',
                download_enabled=True,
                quantize=False,  # Disable quantization for GPU
            )
        except Exception as e:
            logger.error(f"Error creating reader for {languages}: {e}")
            raise

    async def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Optimize image for OCR."""
        try:
            # Check if image is already grayscale
            if len(image.shape) == 2 or (len(image.shape) == 3 and image.shape[2] == 1):
                gray = image
            else:
                # Convert to grayscale only if image is in color
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Enhance contrast using CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(gray)
            
            # Denoise
            denoised = cv2.fastNlMeansDenoising(enhanced)
            
            # Adaptive thresholding
            binary = cv2.adaptiveThreshold(
                denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
            
            return binary
        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            raise

    async def detect_language(self, text: str) -> Tuple[str, float]:
        """Detect language using langid."""
        try:
            if not text.strip():
                return 'unknown', 0.0

            # Detect language
            lang, score = langid.classify(text)
            
            # Convert log probability to confidence score (0-1 range)
            # Using softmax-like normalization
            confidence = 1.0 / (1.0 + np.exp(-score/100))  # Adjusted scaling factor
            
            # Additional validation for very short texts
            if len(text.split()) < 3:
                confidence *= 0.5  # Reduce confidence for very short texts
            
            logger.debug(f"Language detection: {lang}, raw score: {score}, confidence: {confidence}")
            
            return lang, confidence

        except Exception as e:
            logger.error(f"Language detection error: {e}")
            return 'unknown', 0.0

    async def process_image(self, image: np.ndarray) -> Dict:
        """Process image with improved language detection."""
        try:
            processed_img = await self.preprocess_image(image)
            text_results = None
            best_confidence = 0

            # Use CUDA for preprocessing if available
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                logger.info(f"Cuda enabled device count: {cv2.cuda.getCudaEnabledDeviceCount()}")
                
                # Create multiple CUDA streams for parallel processing
                streams = [cv2.cuda.Stream() for _ in range(3)]
                
                # Upload image to GPU using first stream
                gpu_img = cv2.cuda_GpuMat()
                gpu_img.upload(processed_img, streams[0])
                
                # Process on GPU with multiple streams
                if len(processed_img.shape) > 2:
                    gpu_gray = cv2.cuda.cvtColor(gpu_img, cv2.COLOR_BGR2GRAY, streams[0])
                else:
                    gpu_gray = gpu_img
                
                # Enhanced GPU processing in parallel streams
                gpu_enhanced = cv2.cuda.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
                gpu_enhanced.apply(gpu_gray, streams[1])
                
                # Additional GPU processing in parallel
                gpu_bilateral = cv2.cuda.bilateralFilter(gpu_gray, 9, 75, 75, streams[2])
                
                # Merge results
                gpu_result = cv2.cuda.addWeighted(gpu_gray, 0.5, gpu_bilateral, 0.5, 0, streams[1])
                
                # Download result using last stream
                processed_img = gpu_result.download(streams[2])
                
                # Synchronize all streams
                for stream in streams:
                    stream.waitForCompletion()

            # Process text in parallel for each reader
            async def process_reader(reader):
                try:
                    results = reader.readtext(processed_img)
                    if results:
                        confidence = np.mean([res[2] for res in results])
                        return results, confidence
                    return None, 0
                except Exception as e:
                    logger.error(f"Error in OCR: {e}")
                    return None, 0

            # Run readers in parallel
            tasks = [process_reader(reader) for reader in self.readers.values()]
            reader_results = await asyncio.gather(*tasks)

            # Get best result
            for results, confidence in reader_results:
                if results and confidence > best_confidence:
                    best_confidence = confidence
                    text_results = results

            if not text_results:
                return {
                    'language': 'neutral',
                    'confidence': 1.0,
                    'has_text': False
                }

            # Combine all text
            text = ' '.join([res[1] for res in text_results])
            
            # Detect language using langid
            language, lang_confidence = await self.detect_language(text)

            # Combine OCR and language confidence
            final_confidence = (best_confidence + lang_confidence) / 2

            return {
                'language': language,
                'confidence': final_confidence,
                'has_text': True,
                'text': text,
                'ocr_confidence': best_confidence,
                'word_count': len(text.split()),
                'language_details': {
                    'detected_language': language,
                    'language_confidence': lang_confidence,
                    'text_sample': text[:200],
                    'raw_ocr_confidence': best_confidence
                }
            }

        except Exception as e:
            logger.error(f"Error in process_image: {e}")
            raise

# Initialize FastAPI and Language Detector
app = FastAPI(title="Caption Clash Training API")
detector = LanguageDetector()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

async def fetch_image(url: str, use_proxy: bool = True) -> bytes:
    """Fetch image from URL with timeout."""
    try:
        async with httpx.AsyncClient() as client:
            if use_proxy:
                # URL encode the original URL
                encoded_url = quote(url, safe='')
                proxy_url = f"https://caption-clash.com/api/proxy?url={encoded_url}"
                logger.info(f"Using proxy URL: {proxy_url}")
                response = await client.get(proxy_url)
            else:
                response = await client.get(url)
                
            if response.status_code != 200:
                raise HTTPException(status_code=404, detail="Image not found")
            return response.content
    except Exception as e:
        logger.error(f"Error fetching image: {e}")
        # If proxy fails, try direct URL as fallback
        if use_proxy:
            logger.info("Proxy failed, trying direct URL")
            return await fetch_image(url, use_proxy=False)
        raise

@app.get("/")
async def root():
    return {"message": "Caption Clash Training API"}

@app.post("/detect-language")
async def detect_language(request: ImageRequest):
    try:
        logger.info(f"Processing image from URL: {request.url}")
        
        # Fetch image using proxy
        image_data = await asyncio.wait_for(
            fetch_image(str(request.url), use_proxy=True),
            timeout=10.0
        )
        
        # Convert to numpy array for processing
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB first to ensure consistent format
        image = image.convert('RGB')
        image_np = np.array(image)
        
        # Process image with timeout
        result = await asyncio.wait_for(
            detector.process_image(image_np),
            timeout=30.0
        )
        
        return result

    except asyncio.TimeoutError:
        raise HTTPException(status_code=408, detail="Processing timeout")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Add new endpoint to process screenshots from database
@app.post("/process-screenshots")
async def process_screenshots(limit: Optional[int] = 10):
    try:
        # Get unprocessed screenshots
        screenshots = await get_unprocessed_screenshots(limit)
        results = []
        
        for screenshot in screenshots:
            try:
                # Fetch and process image
                image_data = await asyncio.wait_for(
                    fetch_image(screenshot.url),
                    timeout=10.0
                )
                
                # Convert to numpy array
                image = Image.open(io.BytesIO(image_data))
                image = image.convert('RGB')
                image_np = np.array(image)
                
                # Process image
                result = await asyncio.wait_for(
                    detector.process_image(image_np),
                    timeout=30.0
                )
                
                # Update database
                if result['has_text']:
                    await update_screenshot_language(
                        screenshot_id=screenshot.id,
                        language=result['language'],
                        confidence=result['confidence']
                    )
                    
                results.append({
                    'id': screenshot.id,
                    'language': result['language'],
                    'confidence': result['confidence']
                })
                
            except Exception as e:
                logger.error(f"Error processing screenshot {screenshot.id}: {e}")
                results.append({
                    'id': screenshot.id,
                    'error': str(e)
                })
                
        return {
            'processed': len(results),
            'results': results
        }
        
    except Exception as e:
        logger.error(f"Error in batch processing: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Check API and database health."""
    try:
        # Test database connection
        db_status = await test_db_connection()
        
        # Check GPU availability
        gpu_status = {
            "cuda_available": torch.cuda.is_available(),
            "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
        }
        
        return {
            "status": "healthy",
            "database": db_status,
            "gpu": gpu_status,
            "version": "1.0.0"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Health check failed: {str(e)}"
        )

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    try:
        # Initialize database
        init_db()
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise

@app.post("/batch-process")
async def batch_process(batch_size: int = 10):
    """Process a batch of unprocessed screenshots."""
    try:
        # Get unprocessed screenshots
        db = SessionLocal()
        screenshots = db.query(Screenshot)\
            .filter(Screenshot.is_processed == False)\
            .filter(Screenshot.processing_error.is_(None))\
            .limit(batch_size)\
            .all()

        results = {
            'total': len(screenshots),
            'processed': 0,
            'failed': 0,
            'details': []
        }

        for screenshot in screenshots:
            try:
                start_time = datetime.now()
                
                # Use proxy URL for fetching
                image_data = await asyncio.wait_for(
                    fetch_image(screenshot.url, use_proxy=True),
                    timeout=10.0
                )
                
                image = Image.open(io.BytesIO(image_data))
                image = image.convert('RGB')
                image_np = np.array(image)
                
                # Detect language
                detection_result = await asyncio.wait_for(
                    detector.process_image(image_np),
                    timeout=30.0
                )
                
                # Update database
                screenshot.language_code = detection_result['language']
                screenshot.language_confidence = detection_result['confidence']
                screenshot.last_language_check = datetime.now()
                screenshot.is_processed = True
                screenshot.processing_error = None
                
                processing_time = (datetime.now() - start_time).total_seconds()
                
                results['processed'] += 1
                results['details'].append({
                    'id': screenshot.id,
                    'language': detection_result['language'],
                    'confidence': detection_result['confidence'],
                    'processing_time': processing_time
                })

            except Exception as e:
                # Handle errors for individual screenshots
                screenshot.processing_error = str(e)
                screenshot.is_processed = True
                results['failed'] += 1
                results['details'].append({
                    'id': screenshot.id,
                    'error': str(e)
                })
                logger.error(f"Error processing screenshot {screenshot.id}: {e}")

            finally:
                db.commit()

        return results

    except Exception as e:
        logger.error(f"Batch processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()

@app.post("/process-screenshot/{screenshot_id}")
async def process_single_screenshot(screenshot_id: str):
    """Process a single screenshot by ID."""
    try:
        # Get screenshot from database
        db = SessionLocal()
        screenshot = db.query(Screenshot).filter(Screenshot.id == screenshot_id).first()
        
        if not screenshot:
            raise HTTPException(status_code=404, detail="Screenshot not found")

        try:
            start_time = datetime.now()
            
            # Use proxy URL for fetching
            image_data = await asyncio.wait_for(
                fetch_image(screenshot.url, use_proxy=True),
                timeout=10.0
            )
            
            image = Image.open(io.BytesIO(image_data))
            image = image.convert('RGB')
            image_np = np.array(image)
            
            # Detect language
            detection_result = await asyncio.wait_for(
                detector.process_image(image_np),
                timeout=30.0
            )
            
            # Update database
            screenshot.language_code = detection_result.get('language', 'unknown')
            screenshot.language_confidence = detection_result.get('confidence', 0.0)
            screenshot.last_language_check = datetime.now()
            screenshot.is_processed = True
            screenshot.processing_error = None
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            db.commit()
            
            return {
                'id': screenshot.id,
                'language': detection_result.get('language', 'unknown'),
                'confidence': detection_result.get('confidence', 0.0),
                'processing_time': processing_time,
                'text': detection_result.get('text', ''),
                'has_text': detection_result.get('has_text', False),
                'details': detection_result.get('language_details', {})
            }

        except Exception as e:
            # Handle errors
            screenshot.processing_error = str(e)
            screenshot.is_processed = True
            db.commit()
            logger.error(f"Error processing screenshot {screenshot_id}: {e}")
            raise HTTPException(status_code=500, detail=str(e))

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error accessing database: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        db.close()