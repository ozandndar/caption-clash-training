from sqlalchemy import create_engine, Column, String, Float, DateTime, Boolean, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import logging
import os

# Set up logging
logger = logging.getLogger(__name__)

# Get database URL from environment variable
DATABASE_URL = os.getenv('DATABASE_URL')
if not DATABASE_URL:
    raise ValueError("DATABASE_URL environment variable is not set")

# Create SQLAlchemy engine
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Screenshot(Base):
    __tablename__ = "Screenshot"

    id = Column(String, primary_key=True)
    url = Column(String)
    language_code = Column(String(10), nullable=True)
    language_confidence = Column(Float, nullable=True)
    last_language_check = Column(DateTime, nullable=True)
    is_processed = Column(Boolean, default=False)
    processing_error = Column(String, nullable=True)

    __table_args__ = {'schema': 'public'}

async def update_screenshot_language(screenshot_id: str, language: str, confidence: float):
    """Update screenshot with detected language."""
    try:
        db = SessionLocal()
        screenshot = db.query(Screenshot).filter(Screenshot.id == screenshot_id).first()
        
        if screenshot:
            screenshot.language_code = language
            screenshot.language_confidence = confidence
            screenshot.last_language_check = datetime.utcnow()
            screenshot.is_processed = True
            
            db.commit()
            logger.info(f"Updated language for screenshot {screenshot_id}: {language} ({confidence})")
            return True
        else:
            logger.error(f"Screenshot not found: {screenshot_id}")
            return False
            
    except Exception as e:
        logger.error(f"Database error: {e}")
        db.rollback()
        raise
    finally:
        db.close()

async def get_unprocessed_screenshots(limit: int = 100):
    """Get screenshots that need language detection."""
    try:
        db = SessionLocal()
        screenshots = db.query(Screenshot)\
            .filter(Screenshot.is_processed == False)\
            .limit(limit)\
            .all()
        return screenshots
    except Exception as e:
        logger.error(f"Database error: {e}")
        raise
    finally:
        db.close()

def get_db():
    """Get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Create tables
def init_db():
    """Initialize database tables."""
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.error(f"Error creating database tables: {e}")
        raise

# Update test_db_connection to create tables if they don't exist
async def test_db_connection():
    """Test database connection and return status."""
    try:
        db = SessionLocal()
        
        # Just try a simple PostgreSQL version query
        result = db.execute(text("SELECT version()"))
        version = result.scalar()
        
        # Try to list all tables
        result = db.execute(text("""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = 'public'
        """))
        tables = [row[0] for row in result]
        
        # Get table structure if Screenshot exists
        table_info = None
        if 'Screenshot' in tables:
            result = db.execute(text("""
                SELECT column_name, data_type 
                FROM information_schema.columns 
                WHERE table_name = 'Screenshot'
            """))
            table_info = {row[0]: row[1] for row in result}
        
        db.close()
        
        return {
            "connected": True,
            "version": version,
            "tables": tables,
            "screenshot_table": table_info
        }
    except Exception as e:
        logger.error(f"Database connection test failed: {e}")
        return {
            "connected": False,
            "error": str(e)
        } 