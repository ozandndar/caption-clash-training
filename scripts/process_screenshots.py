import sys
import os
import asyncio
import logging
from datetime import datetime
from pathlib import Path

# Add src directory to Python path
src_path = str(Path(__file__).parent.parent / 'src')
sys.path.append(src_path)

# Change relative imports to absolute imports
from src.main import LanguageDetector, fetch_image
from src.database import Screenshot, SessionLocal, init_db
from PIL import Image
import numpy as np
import io

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

async def process_all_screenshots(batch_size: int = 100):
    """Process all unprocessed screenshots."""
    try:
        detector = LanguageDetector()
        db = SessionLocal()
        
        # Get initial count
        total_unprocessed = db.query(Screenshot)\
            .filter(Screenshot.is_processed == False)\
            .filter(Screenshot.processing_error.is_(None))\
            .count()
            
        logger.info(f"Found {total_unprocessed} unprocessed screenshots")
        
        processed = 0
        failed = 0
        last_id = None
        
        while True:
            # Get next batch
            batch = db.query(Screenshot)\
                .filter(Screenshot.is_processed == False)\
                .filter(Screenshot.processing_error.is_(None))
            
            if last_id:
                batch = batch.filter(Screenshot.id > last_id)
                
            batch = batch.order_by(Screenshot.id)\
                .limit(batch_size)\
                .all()
            
            if not batch:
                break
                
            batch_start = datetime.now()
            
            # Process each screenshot
            for screenshot in batch:
                try:
                    start_time = datetime.now()
                    
                    # Fetch and process image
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
                    
                    if detection_result.get('has_text', False):
                        # Update database with language info
                        screenshot.language_code = detection_result.get('language', 'unknown')
                        screenshot.language_confidence = detection_result.get('confidence', 0.0)
                        screenshot.last_language_check = datetime.now()
                        screenshot.is_processed = True
                        screenshot.processing_error = None
                    else:
                        # Mark as processed but neutral
                        screenshot.language_code = 'neutral'
                        screenshot.language_confidence = 1.0
                        screenshot.last_language_check = datetime.now()
                        screenshot.is_processed = True
                        screenshot.processing_error = None
                    
                    processing_time = (datetime.now() - start_time).total_seconds()
                    
                    # Log success
                    logger.info(
                        f"Processed {screenshot.id}: "
                        f"language={screenshot.language_code}, "
                        f"confidence={screenshot.language_confidence:.2f}, "
                        f"time={processing_time:.2f}s"
                    )
                    
                    processed += 1
                    last_id = screenshot.id
                    
                    # Commit each screenshot
                    db.commit()
                    
                    # Small delay to prevent overloading
                    await asyncio.sleep(0.1)
                    
                except Exception as e:
                    logger.error(f"Error processing screenshot {screenshot.id}: {e}")
                    screenshot.processing_error = str(e)
                    screenshot.is_processed = True
                    failed += 1
                    last_id = screenshot.id
                    db.commit()
            
            batch_duration = (datetime.now() - batch_start).total_seconds()
            remaining = total_unprocessed - (processed + failed)
            
            logger.info(
                f"Batch completed: {processed} processed, {failed} failed, "
                f"{remaining} remaining. Batch took {batch_duration:.2f}s"
            )
            
            # Save progress to file
            with open('progress.txt', 'w') as f:
                f.write(f"Last ID: {last_id}\n")
                f.write(f"Processed: {processed}\n")
                f.write(f"Failed: {failed}\n")
                f.write(f"Remaining: {remaining}\n")
                f.write(f"Last Batch Duration: {batch_duration:.2f}s\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
    
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        raise
    finally:
        db.close()
        
    return {
        'processed': processed,
        'failed': failed,
        'last_id': last_id
    }

if __name__ == "__main__":
    try:
        logger.info("Starting screenshot processing script")
        asyncio.run(process_all_screenshots(batch_size=100))
        logger.info("Processing completed successfully")
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        raise 