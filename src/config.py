"""
Configuration management for the High-Resolution Image Generator.
Loads settings from environment variables with defaults.
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for the application."""
    
    # =============================================================================
    # DATABASE CONFIGURATION
    # =============================================================================
    DATABASE_PATH = os.getenv('DATABASE_PATH', 'image_enhancement.db')
    
    # =============================================================================
    # MODEL CONFIGURATION
    # =============================================================================
    # ESRGAN Settings
    ESRGAN_MODEL = os.getenv('ESRGAN_MODEL', 'RealESRGAN_x4plus')
    ESRGAN_DEVICE = os.getenv('ESRGAN_DEVICE', 'auto')
    
    # YOLOv8 Settings
    YOLOV8_MODEL = os.getenv('YOLOV8_MODEL', 'yolov8n.pt')
    YOLOV8_CONFIDENCE_THRESHOLD = float(os.getenv('YOLOV8_CONFIDENCE_THRESHOLD', '0.5'))
    
    # Llama Settings
    LLAMA_MODEL = os.getenv('LLAMA_MODEL', 'meta-llama/Llama-2-7b-chat-hf')
    LLAMA_MAX_LENGTH = int(os.getenv('LLAMA_MAX_LENGTH', '200'))
    LLAMA_DEVICE = os.getenv('LLAMA_DEVICE', 'auto')
    
    # =============================================================================
    # API CONFIGURATION
    # =============================================================================
    API_HOST = os.getenv('API_HOST', '0.0.0.0')
    API_PORT = int(os.getenv('API_PORT', '8000'))
    API_RELOAD = os.getenv('API_RELOAD', 'true').lower() == 'true'
    API_WORKERS = int(os.getenv('API_WORKERS', '1'))
    
    # File Upload Settings
    MAX_FILE_SIZE = os.getenv('MAX_FILE_SIZE', '50MB')
    MAX_BATCH_SIZE = int(os.getenv('MAX_BATCH_SIZE', '100'))
    
    @property
    def max_file_size_bytes(self):
        """Convert MAX_FILE_SIZE to bytes."""
        size_str = self.MAX_FILE_SIZE.upper()
        if size_str.endswith('MB'):
            return int(size_str[:-2]) * 1024 * 1024
        elif size_str.endswith('GB'):
            return int(size_str[:-2]) * 1024 * 1024 * 1024
        else:
            return int(size_str)
    
    # =============================================================================
    # LOGGING CONFIGURATION
    # =============================================================================
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')
    LOG_FILE = os.getenv('LOG_FILE', 'logs/app.log')
    LOG_FORMAT = os.getenv('LOG_FORMAT', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # =============================================================================
    # DATASET PATHS
    # =============================================================================
    ART_DATASET_PATH = Path(os.getenv('ART_DATASET_PATH', 'datasets/art/'))
    MEDICAL_DATASET_PATH = Path(os.getenv('MEDICAL_DATASET_PATH', 'datasets/medical/'))
    SATELLITE_DATASET_PATH = Path(os.getenv('SATELLITE_DATASET_PATH', 'datasets/satellite/'))
    
    # Training data paths
    ART_TRAIN_IMAGES = Path(os.getenv('ART_TRAIN_IMAGES', 'datasets/art/train/'))
    ART_VAL_IMAGES = Path(os.getenv('ART_VAL_IMAGES', 'datasets/art/val/'))
    
    MEDICAL_TRAIN_IMAGES = Path(os.getenv('MEDICAL_TRAIN_IMAGES', 'datasets/medical/train/'))
    MEDICAL_VAL_IMAGES = Path(os.getenv('MEDICAL_VAL_IMAGES', 'datasets/medical/val/'))
    
    SATELLITE_TRAIN_IMAGES = Path(os.getenv('SATELLITE_TRAIN_IMAGES', 'datasets/satellite/train/'))
    SATELLITE_VAL_IMAGES = Path(os.getenv('SATELLITE_VAL_IMAGES', 'datasets/satellite/val/'))
    
    # =============================================================================
    # HUGGING FACE CONFIGURATION
    # =============================================================================
    HF_TOKEN = os.getenv('HF_TOKEN')
    
    # =============================================================================
    # PERFORMANCE TUNING
    # =============================================================================
    ENABLE_GPU = os.getenv('ENABLE_GPU', 'true').lower() == 'true'
    TORCH_THREADS = int(os.getenv('TORCH_THREADS', '4'))
    OMP_NUM_THREADS = int(os.getenv('OMP_NUM_THREADS', '4'))
    
    # Memory management
    TORCH_CUDA_ALLOC_CONF = os.getenv('TORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
    
    # =============================================================================
    # DEVELOPMENT SETTINGS
    # =============================================================================
    DEBUG = os.getenv('DEBUG', 'false').lower() == 'true'
    TESTING = os.getenv('TESTING', 'false').lower() == 'true'
    
    # Sample data generation
    GENERATE_SAMPLE_DATA = os.getenv('GENERATE_SAMPLE_DATA', 'true').lower() == 'true'
    SAMPLE_DATA_COUNT = int(os.getenv('SAMPLE_DATA_COUNT', '10'))
    
    # =============================================================================
    # DERIVED PATHS
    # =============================================================================
    @property
    def project_root(self):
        """Get project root directory."""
        return Path(__file__).parent.parent
    
    @property
    def logs_dir(self):
        """Get logs directory path."""
        logs_path = self.project_root / 'logs'
        logs_path.mkdir(exist_ok=True)
        return logs_path
    
    @property
    def datasets_dir(self):
        """Get datasets directory path."""
        datasets_path = self.project_root / 'datasets'
        datasets_path.mkdir(exist_ok=True)
        return datasets_path
    
    def setup_torch_settings(self):
        """Setup PyTorch environment settings."""
        import torch
        
        # Set number of threads
        torch.set_num_threads(self.TORCH_THREADS)
        os.environ['OMP_NUM_THREADS'] = str(self.OMP_NUM_THREADS)
        
        # Set CUDA memory allocation config
        if self.ENABLE_GPU and torch.cuda.is_available():
            os.environ['TORCH_CUDA_ALLOC_CONF'] = self.TORCH_CUDA_ALLOC_CONF
    
    def setup_logging(self):
        """Setup logging configuration."""
        import logging
        
        # Ensure logs directory exists
        log_file_path = self.logs_dir / Path(self.LOG_FILE).name
        
        # Configure logging
        logging.basicConfig(
            level=getattr(logging, self.LOG_LEVEL),
            format=self.LOG_FORMAT,
            handlers=[
                logging.FileHandler(log_file_path),
                logging.StreamHandler()
            ]
        )
    
    def validate_config(self):
        """Validate configuration settings."""
        errors = []
        
        # Check required directories
        if not self.project_root.exists():
            errors.append(f"Project root not found: {self.project_root}")
        
        # Check file size format
        try:
            self.max_file_size_bytes
        except ValueError as e:
            errors.append(f"Invalid MAX_FILE_SIZE format: {self.MAX_FILE_SIZE}")
        
        # Check numeric values
        if self.API_PORT < 1 or self.API_PORT > 65535:
            errors.append(f"Invalid API_PORT: {self.API_PORT}")
        
        if self.MAX_BATCH_SIZE < 1:
            errors.append(f"Invalid MAX_BATCH_SIZE: {self.MAX_BATCH_SIZE}")
        
        if errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")
        
        return True
    
    def create_dataset_directories(self):
        """Create dataset directory structure."""
        domains = ['art', 'medical', 'satellite']
        splits = ['train', 'val', 'test']
        
        for domain in domains:
            domain_path = self.datasets_dir / domain
            domain_path.mkdir(exist_ok=True)
            
            for split in splits:
                split_path = domain_path / split
                split_path.mkdir(exist_ok=True)
                
                # Create subdirectories for different data types
                (split_path / 'low_res').mkdir(exist_ok=True)
                (split_path / 'high_res').mkdir(exist_ok=True)
                (split_path / 'labels').mkdir(exist_ok=True)  # For object detection labels


# Global configuration instance
config = Config()

# Initialize configuration on import
try:
    config.validate_config()
    config.setup_torch_settings()
    config.setup_logging()
    config.create_dataset_directories()
except Exception as e:
    print(f"Warning: Configuration setup failed: {e}")
    print("Using default settings...")