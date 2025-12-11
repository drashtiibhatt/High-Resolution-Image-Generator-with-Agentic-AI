"""
SQLite database connection and schema management for image enhancement system.
Stores images, metadata, enhancement metrics, object detection results, and summaries.
"""

import sqlite3
import os
import logging
from typing import Optional, Dict, List, Any
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """Manages SQLite database operations for the image enhancement system."""
    
    def __init__(self, db_path: str = "image_enhancement.db"):
        """
        Initialize database connection and create tables if they don't exist.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Create database tables if they don't exist."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Create images table to store original and enhanced images
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS images (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        filename VARCHAR(255) NOT NULL,
                        original_image BLOB NOT NULL,
                        enhanced_image BLOB,
                        original_file_path VARCHAR(500),  -- Path to original image file
                        enhanced_file_path VARCHAR(500),  -- Path to enhanced image file
                        image_type VARCHAR(50) NOT NULL,  -- 'art', 'medical', 'satellite'
                        format VARCHAR(10) NOT NULL,      -- 'PNG', 'JPEG', 'DICOM', 'TIFF'
                        original_size VARCHAR(20),        -- e.g., '64x64'
                        enhanced_size VARCHAR(20),        -- e.g., '256x256'
                        upload_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        processing_timestamp TIMESTAMP
                    )
                ''')
                
                # Create comprehensive metrics table for all quality metrics
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id INTEGER NOT NULL,
                        domain TEXT NOT NULL,
                        
                        -- Enhancement metrics
                        psnr REAL,
                        ssim REAL,
                        lpips REAL,
                        mse REAL,
                        enhancement_time REAL,
                        
                        -- Detection metrics
                        precision_score REAL,
                        recall_score REAL,
                        map_score REAL,
                        f1_score REAL,
                        detection_time REAL,
                        false_positive_rate REAL,
                        
                        -- Summary metrics
                        bleu_score REAL,
                        rouge_l_score REAL,
                        summary_length INTEGER,
                        domain_relevance REAL,
                        generation_time REAL,
                        
                        -- System metrics
                        total_processing_time REAL,
                        memory_usage_mb REAL,
                        api_response_time REAL,
                        
                        -- Overall assessment
                        overall_pass_rate REAL,
                        enhancement_quality_score REAL,
                        
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (image_id) REFERENCES images (id)
                    )
                ''')
                
                # Create objects table for detected objects
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS detected_objects (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id INTEGER NOT NULL,
                        class_name VARCHAR(100) NOT NULL,
                        confidence REAL NOT NULL,
                        bbox_x INTEGER,
                        bbox_y INTEGER,
                        bbox_width INTEGER,
                        bbox_height INTEGER,
                        model_used VARCHAR(100) DEFAULT 'YOLOv8',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (image_id) REFERENCES images (id)
                    )
                ''')
                
                # Create summaries table for generated summaries
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS summaries (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id INTEGER NOT NULL,
                        summary_text TEXT NOT NULL,
                        word_count INTEGER,
                        domain_context VARCHAR(50),  -- 'art', 'medical', 'satellite'
                        model_used VARCHAR(100) DEFAULT 'Llama3',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (image_id) REFERENCES images (id)
                    )
                ''')
                
                # Create query_history table for LangChain query context
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS query_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        image_id INTEGER,
                        query_text TEXT NOT NULL,
                        response_text TEXT NOT NULL,
                        query_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (image_id) REFERENCES images (id)
                    )
                ''')
                
                conn.commit()
                logger.info("Database initialized successfully")
                
                # Run database migrations for schema updates
                self._run_migrations()
                
        except sqlite3.Error as e:
            logger.error(f"Database initialization error: {e}")
            raise
    
    def _run_migrations(self):
        """Run database migrations to update schema for new features."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Check if file path columns exist, if not add them
                cursor.execute("PRAGMA table_info(images)")
                columns = [column[1] for column in cursor.fetchall()]
                
                if 'original_file_path' not in columns:
                    logger.info("Adding original_file_path column to images table")
                    cursor.execute('ALTER TABLE images ADD COLUMN original_file_path VARCHAR(500)')
                
                if 'enhanced_file_path' not in columns:
                    logger.info("Adding enhanced_file_path column to images table")
                    cursor.execute('ALTER TABLE images ADD COLUMN enhanced_file_path VARCHAR(500)')
                
                conn.commit()
                logger.info("Database migrations completed successfully")
                
        except sqlite3.Error as e:
            logger.error(f"Database migration error: {e}")
            # Don't raise here - migrations should be non-fatal
    
    def store_image(self, filename: str, original_image: bytes, 
                   image_type: str, format_type: str, 
                   original_size: str, original_file_path: str = None) -> int:
        """
        Store original image in database.
        
        Args:
            filename: Original filename
            original_image: Image data as bytes
            image_type: Domain type ('art', 'medical', 'satellite')
            format_type: Image format ('PNG', 'JPEG', 'DICOM', 'TIFF')
            original_size: Original dimensions (e.g., '64x64')
            
        Returns:
            Image ID
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO images (filename, original_image, image_type, format, original_size, original_file_path)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (filename, original_image, image_type, format_type, original_size, original_file_path))
                
                image_id = cursor.lastrowid
                conn.commit()
                logger.info(f"Image stored with ID: {image_id}")
                return image_id
                
        except sqlite3.Error as e:
            logger.error(f"Error storing image: {e}")
            raise
    
    def update_enhanced_image(self, image_id: int, enhanced_image: bytes, 
                            enhanced_size: str, enhanced_file_path: str = None):
        """
        Update image record with enhanced version.
        
        Args:
            image_id: Image ID
            enhanced_image: Enhanced image data as bytes
            enhanced_size: Enhanced dimensions (e.g., '256x256')
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    UPDATE images 
                    SET enhanced_image = ?, enhanced_size = ?, enhanced_file_path = ?, processing_timestamp = ?
                    WHERE id = ?
                ''', (enhanced_image, enhanced_size, enhanced_file_path, datetime.now(), image_id))
                
                conn.commit()
                logger.info(f"Enhanced image updated for ID: {image_id}")
                
        except sqlite3.Error as e:
            logger.error(f"Error updating enhanced image: {e}")
            raise
    
    def store_comprehensive_metrics(self, image_id: int, metrics_data: Dict[str, Any]):
        """
        Store comprehensive metrics from metrics agent.
        
        Args:
            image_id: Image ID
            metrics_data: Aggregated metrics dictionary from metrics agent
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Extract metrics from aggregated data
                agg_metrics = metrics_data.get('aggregated_metrics', {})
                enh = agg_metrics.get('enhancement', {})
                det = agg_metrics.get('detection', {})
                summ = agg_metrics.get('summary', {})
                sys = agg_metrics.get('system', {})
                overall = metrics_data.get('overall_assessment', {})
                
                cursor.execute('''
                    INSERT INTO metrics (
                        image_id, domain,
                        -- Enhancement metrics
                        psnr, ssim, lpips, mse, enhancement_time,
                        -- Detection metrics
                        precision_score, recall_score, map_score, f1_score, 
                        detection_time, false_positive_rate,
                        -- Summary metrics
                        bleu_score, rouge_l_score, summary_length, domain_relevance, generation_time,
                        -- System metrics
                        total_processing_time, memory_usage_mb, api_response_time,
                        -- Overall assessment
                        overall_pass_rate, enhancement_quality_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    image_id, enh.get('domain', 'unknown'),
                    # Enhancement
                    enh.get('psnr'), enh.get('ssim'), enh.get('lpips'), enh.get('mse'), enh.get('processing_time'),
                    # Detection
                    det.get('precision'), det.get('recall'), det.get('map_score'), det.get('f1_score'),
                    det.get('processing_time'), det.get('false_positive_rate'),
                    # Summary
                    summ.get('bleu_score'), summ.get('rouge_l_score'), summ.get('word_count'), 
                    summ.get('domain_relevance'), summ.get('processing_time'),
                    # System
                    sys.get('total_processing_time'), sys.get('memory_usage_mb'), sys.get('api_response_time'),
                    # Overall
                    overall.get('overall_pass_rate'), overall.get('enhancement_quality_score')
                ))
                
                conn.commit()
                logger.info(f"Comprehensive metrics stored for image ID: {image_id}")
                
        except sqlite3.Error as e:
            logger.error(f"Error storing comprehensive metrics: {e}")
            raise
    
    def store_legacy_metrics(self, image_id: int, psnr: float, ssim: float, 
                     processing_time: float):
        """Store basic enhancement quality metrics (legacy method)."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO metrics (image_id, domain, psnr, ssim, enhancement_time)
                    VALUES (?, ?, ?, ?, ?)
                ''', (image_id, 'unknown', psnr, ssim, processing_time))
                
                conn.commit()
                logger.info(f"Legacy metrics stored for image ID: {image_id}")
                
        except sqlite3.Error as e:
            logger.error(f"Error storing legacy metrics: {e}")
            raise
    
    def store_detected_objects(self, image_id: int, objects: List[Dict]):
        """
        Store detected objects.
        
        Args:
            image_id: Image ID
            objects: List of detected objects with class_name, confidence, bbox
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                for obj in objects:
                    cursor.execute('''
                        INSERT INTO detected_objects 
                        (image_id, class_name, confidence, bbox_x, bbox_y, bbox_width, bbox_height)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        image_id, 
                        obj['class_name'], 
                        obj['confidence'],
                        obj.get('bbox_x'),
                        obj.get('bbox_y'),
                        obj.get('bbox_width'),
                        obj.get('bbox_height')
                    ))
                
                conn.commit()
                logger.info(f"Stored {len(objects)} objects for image ID: {image_id}")
                
        except sqlite3.Error as e:
            logger.error(f"Error storing detected objects: {e}")
            raise
    
    def store_summary(self, image_id: int, summary_text: str, 
                     domain_context: str):
        """Store generated summary."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                word_count = len(summary_text.split())
                
                cursor.execute('''
                    INSERT INTO summaries (image_id, summary_text, word_count, domain_context)
                    VALUES (?, ?, ?, ?)
                ''', (image_id, summary_text, word_count, domain_context))
                
                conn.commit()
                logger.info(f"Summary stored for image ID: {image_id}")
                
        except sqlite3.Error as e:
            logger.error(f"Error storing summary: {e}")
            raise
    
    def store_query(self, image_id: Optional[int], query_text: str, 
                   response_text: str):
        """Store query and response for LangChain memory."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO query_history (image_id, query_text, response_text)
                    VALUES (?, ?, ?)
                ''', (image_id, query_text, response_text))
                
                conn.commit()
                logger.info("Query-response pair stored")
                
        except sqlite3.Error as e:
            logger.error(f"Error storing query: {e}")
            raise
    
    def get_image_data(self, image_id: int) -> Optional[Dict]:
        """Get complete image data including metrics, objects, and summary."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                
                # Get image data
                cursor.execute('SELECT * FROM images WHERE id = ?', (image_id,))
                image = cursor.fetchone()
                
                if not image:
                    return None
                
                # Get comprehensive metrics
                cursor.execute('SELECT * FROM metrics WHERE image_id = ? ORDER BY created_at DESC LIMIT 1', (image_id,))
                metrics = cursor.fetchone()
                
                # Get detected objects
                cursor.execute('SELECT * FROM detected_objects WHERE image_id = ?', (image_id,))
                objects = cursor.fetchall()
                
                # Get summary
                cursor.execute('SELECT * FROM summaries WHERE image_id = ?', (image_id,))
                summary = cursor.fetchone()
                
                return {
                    'image': dict(image) if image else None,
                    'metrics': dict(metrics) if metrics else None,
                    'objects': [dict(obj) for obj in objects],
                    'summary': dict(summary) if summary else None
                }
                
        except sqlite3.Error as e:
            logger.error(f"Error retrieving image data: {e}")
            raise
    
    def get_recent_queries(self, limit: int = 10) -> List[Dict]:
        """Get recent query history for LangChain context."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM query_history 
                    ORDER BY query_timestamp DESC 
                    LIMIT ?
                ''', (limit,))
                
                return [dict(row) for row in cursor.fetchall()]
                
        except sqlite3.Error as e:
            logger.error(f"Error retrieving query history: {e}")
            raise
    
    def get_metrics_by_domain(self, domain: str, limit: int = 50) -> List[Dict]:
        """Get metrics filtered by domain for analysis."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT m.*, i.filename, i.image_type 
                    FROM metrics m
                    JOIN images i ON m.image_id = i.id
                    WHERE m.domain = ? 
                    ORDER BY m.created_at DESC 
                    LIMIT ?
                ''', (domain, limit))
                
                return [dict(row) for row in cursor.fetchall()]
                
        except sqlite3.Error as e:
            logger.error(f"Error retrieving domain metrics: {e}")
            raise
    
    def get_performance_summary(self, days: int = 7) -> Dict[str, Any]:
        """Get performance summary for dashboard."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                
                # Get summary by domain for the last N days
                cursor.execute('''
                    SELECT 
                        domain,
                        COUNT(*) as total_processed,
                        AVG(psnr) as avg_psnr,
                        AVG(ssim) as avg_ssim,
                        AVG(precision_score) as avg_precision,
                        AVG(recall_score) as avg_recall,
                        AVG(bleu_score) as avg_bleu,
                        AVG(rouge_l_score) as avg_rouge,
                        AVG(total_processing_time) as avg_processing_time,
                        AVG(overall_pass_rate) as avg_pass_rate
                    FROM metrics 
                    WHERE created_at >= datetime('now', '-{} days')
                    GROUP BY domain
                '''.format(days))
                
                results = cursor.fetchall()
                return {
                    'summary_period_days': days,
                    'domain_performance': [dict(row) for row in results]
                }
                
        except sqlite3.Error as e:
            logger.error(f"Error retrieving performance summary: {e}")
            raise
    
    def get_metrics_trends(self, domain: str = None, days: int = 30) -> List[Dict]:
        """Get metrics trends over time for analysis."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                
                base_query = '''
                    SELECT 
                        DATE(created_at) as date,
                        domain,
                        AVG(psnr) as avg_psnr,
                        AVG(ssim) as avg_ssim,
                        AVG(overall_pass_rate) as avg_pass_rate,
                        COUNT(*) as daily_count
                    FROM metrics 
                    WHERE created_at >= datetime('now', '-{} days')
                '''.format(days)
                
                if domain:
                    cursor.execute(base_query + ' AND domain = ? GROUP BY DATE(created_at), domain ORDER BY date', (domain,))
                else:
                    cursor.execute(base_query + ' GROUP BY DATE(created_at), domain ORDER BY date')
                
                return [dict(row) for row in cursor.fetchall()]
                
        except sqlite3.Error as e:
            logger.error(f"Error retrieving metrics trends: {e}")
            raise
    
    def get_recent_images(self, limit: int = 10) -> List[Dict]:
        """
        Get list of recent processed images.
        
        Args:
            limit: Maximum number of images to return
            
        Returns:
            List of image dictionaries with basic information
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT 
                        id,
                        filename,
                        image_type,
                        format,
                        original_size,
                        enhanced_size,
                        upload_timestamp,
                        processing_timestamp
                    FROM images 
                    ORDER BY upload_timestamp DESC 
                    LIMIT ?
                ''', (limit,))
                
                return [dict(row) for row in cursor.fetchall()]
                
        except sqlite3.Error as e:
            logger.error(f"Error retrieving recent images: {e}")
            return []


# Global database instance
db_manager = DatabaseManager()