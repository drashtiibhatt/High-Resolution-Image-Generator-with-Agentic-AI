"""Agent modules for object detection, summarization, and query answering."""

from .detect import YOLOv8Detector, detector
from .summarize import Llama3Summarizer, summarizer  
from .query import QueryAnsweringAgent, query_agent
from .image_enhancement_agent import ImageEnhancementAgent, image_agent
from .metrics_agent import MetricsAgent

# For backwards compatibility, create enhancer alias
enhancer = image_agent

__all__ = [
    'YOLOv8Detector', 'detector',
    'Llama3Summarizer', 'summarizer', 
    'QueryAnsweringAgent', 'query_agent',
    'ImageEnhancementAgent', 'image_agent', 'enhancer',
    'MetricsAgent'
]