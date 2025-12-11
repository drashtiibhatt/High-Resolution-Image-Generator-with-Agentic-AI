"""
LangChain-based query answering module.
Answers user queries about enhancement results, detected objects, and metrics using memory context.
"""

from langchain.llms.base import LLM
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain
from langchain.schema import BaseMessage, HumanMessage, AIMessage
from langchain.callbacks.manager import CallbackManagerForLLMRun
import logging
from typing import Dict, List, Optional, Any
import json
import re
from datetime import datetime

from ..storage.database import db_manager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LocalLLM(LLM):
    """Simple local LLM wrapper for query answering."""
    
    @property
    def _llm_type(self) -> str:
        return "local"
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Simple rule-based response generation."""
        return self._generate_response(prompt)
    
    def _generate_response(self, prompt: str) -> str:
        """Generate response using rule-based approach."""
        prompt_lower = prompt.lower()
        
        # Simple keyword-based responses
        if 'psnr' in prompt_lower:
            return "PSNR (Peak Signal-to-Noise Ratio) measures image quality. Higher values indicate better quality."
        
        if 'ssim' in prompt_lower:
            return "SSIM (Structural Similarity Index) measures structural similarity. Values closer to 1.0 indicate better similarity."
        
        if 'object' in prompt_lower and 'detect' in prompt_lower:
            return "Object detection was performed using YOLOv8 to identify various items in the enhanced image."
        
        if 'enhance' in prompt_lower:
            return "Image enhancement was performed using ESRGAN (Enhanced Super-Resolution GAN) to improve image quality and resolution."
        
        return "I can help you with questions about image enhancement results, detected objects, and quality metrics."

class QueryAnsweringAgent:
    """LangChain-based agent for answering queries about image enhancement results."""
    
    def __init__(self):
        """Initialize the query answering agent."""
        self.llm = LocalLLM()
        self.memory = ConversationBufferMemory()
        self.conversation = ConversationChain(
            llm=self.llm,
            memory=self.memory,
            verbose=False
        )
        self.current_context = {}
        logger.info("Query answering agent initialized")
    
    def set_context(self, image_id: int, enhancement_data: Dict, 
                   detection_data: List[Dict], summary: str):
        """
        Set context for current image data.
        
        Args:
            image_id: Current image ID
            enhancement_data: Enhancement results and metrics
            detection_data: Detected objects data
            summary: Generated summary
        """
        self.current_context = {
            'image_id': image_id,
            'enhancement_data': enhancement_data,
            'detection_data': detection_data,
            'summary': summary,
            'timestamp': datetime.now().isoformat()
        }
        
        # Update memory with current context
        context_message = f"""Current image analysis context:
        - Image ID: {image_id}
        - Enhancement metrics: {json.dumps(enhancement_data, indent=2)}
        - Detected objects: {len(detection_data)} objects found
        - Summary: {summary}
        """
        
        self.memory.chat_memory.add_user_message(f"Context update: {context_message}")
        self.memory.chat_memory.add_ai_message("Context received and stored.")
        
        logger.info(f"Context set for image ID: {image_id}")
    
    def answer_query(self, query: str, image_id: Optional[int] = None) -> str:
        """
        Answer user query about enhancement results.
        
        Args:
            query: User query
            image_id: Optional specific image ID to query about
            
        Returns:
            Response to the query
        """
        try:
            logger.info(f"Processing query: {query}")
            
            # If image_id is provided and different from current context, load that context
            if image_id and image_id != self.current_context.get('image_id'):
                self._load_context_from_db(image_id)
            
            # Process query with context
            response = self._process_contextual_query(query)
            
            # Store query-response pair in database
            db_manager.store_query(
                image_id=self.current_context.get('image_id'),
                query_text=query,
                response_text=response
            )
            
            return response
            
        except Exception as e:
            logger.error(f"Error answering query: {e}")
            return "I apologize, but I encountered an error processing your query. Please try again."
    
    def _load_context_from_db(self, image_id: int):
        """Load context from database for specific image."""
        try:
            data = db_manager.get_image_data(image_id)
            
            if data:
                enhancement_data = data.get('metrics', {})
                detection_data = data.get('objects', [])
                summary_data = data.get('summary', {})
                summary = summary_data.get('summary_text', '') if summary_data else ''
                
                self.set_context(image_id, enhancement_data, detection_data, summary)
                
        except Exception as e:
            logger.error(f"Error loading context from DB: {e}")
    
    def _process_contextual_query(self, query: str) -> str:
        """Process query with current context."""
        query_lower = query.lower()
        context = self.current_context
        
        # PSNR queries
        if 'psnr' in query_lower:
            psnr = context.get('enhancement_data', {}).get('psnr')
            if psnr:
                return f"The PSNR (Peak Signal-to-Noise Ratio) for this image is {psnr} dB. " \
                       f"This indicates {'excellent' if psnr > 35 else 'good' if psnr > 30 else 'moderate'} image quality."
            else:
                return "PSNR metric is not available for this image."
        
        # SSIM queries
        if 'ssim' in query_lower:
            ssim = context.get('enhancement_data', {}).get('ssim')
            if ssim:
                return f"The SSIM (Structural Similarity Index) for this image is {ssim}. " \
                       f"This indicates {'excellent' if ssim > 0.9 else 'good' if ssim > 0.8 else 'moderate'} structural similarity."
            else:
                return "SSIM metric is not available for this image."
        
        # Object detection queries
        if any(word in query_lower for word in ['object', 'detect', 'found', 'identified']):
            detection_data = context.get('detection_data', [])
            
            if detection_data:
                object_counts = {}
                for obj in detection_data:
                    class_name = obj['class_name']
                    object_counts[class_name] = object_counts.get(class_name, 0) + 1
                
                response = f"I detected {len(detection_data)} object(s) in the image:\n"
                for class_name, count in object_counts.items():
                    confidence_values = [obj['confidence'] for obj in detection_data if obj['class_name'] == class_name]
                    avg_confidence = sum(confidence_values) / len(confidence_values)
                    
                    if count == 1:
                        response += f"- 1 {class_name} (confidence: {avg_confidence:.2f})\n"
                    else:
                        response += f"- {count} {class_name}s (avg confidence: {avg_confidence:.2f})\n"
                
                return response.strip()
            else:
                return "No objects were detected in this image."
        
        # Enhancement process queries
        if any(word in query_lower for word in ['enhance', 'improve', 'quality', 'resolution']):
            enhancement_data = context.get('enhancement_data', {})
            
            if enhancement_data:
                original_size = enhancement_data.get('original_size', 'unknown')
                enhanced_size = enhancement_data.get('enhanced_size', 'unknown')
                processing_time = enhancement_data.get('processing_time', 'unknown')
                model_used = enhancement_data.get('model_used', 'ESRGAN')
                
                return f"The image was enhanced using {model_used} from {original_size} to {enhanced_size} " \
                       f"in {processing_time:.2f} seconds. The enhancement improved image quality and resolution."
            else:
                return "Enhancement information is not available for this image."
        
        # Size and dimensions queries
        if any(word in query_lower for word in ['size', 'dimension', 'resolution']):
            enhancement_data = context.get('enhancement_data', {})
            original_size = enhancement_data.get('original_size', 'unknown')
            enhanced_size = enhancement_data.get('enhanced_size', 'unknown')
            
            return f"Original image size: {original_size}\nEnhanced image size: {enhanced_size}"
        
        # Processing time queries
        if any(word in query_lower for word in ['time', 'speed', 'duration', 'fast', 'slow']):
            processing_time = context.get('enhancement_data', {}).get('processing_time')
            
            if processing_time:
                return f"The image processing took {processing_time:.2f} seconds to complete."
            else:
                return "Processing time information is not available."
        
        # Summary queries
        if any(word in query_lower for word in ['summary', 'overview', 'describe', 'what happened']):
            summary = context.get('summary', '')
            
            if summary:
                return f"Here's a summary of the image processing:\n\n{summary}"
            else:
                return "Summary is not available for this image."
        
        # Confidence queries
        if 'confidence' in query_lower:
            detection_data = context.get('detection_data', [])
            
            if detection_data:
                confidences = [obj['confidence'] for obj in detection_data]
                avg_confidence = sum(confidences) / len(confidences)
                max_confidence = max(confidences)
                min_confidence = min(confidences)
                
                return f"Detection confidence statistics:\n" \
                       f"- Average: {avg_confidence:.3f}\n" \
                       f"- Highest: {max_confidence:.3f}\n" \
                       f"- Lowest: {min_confidence:.3f}"
            else:
                return "No detection confidence data available."
        
        # Fallback to conversation chain
        try:
            response = self.conversation.predict(input=query)
            return response
        except:
            return "I can help you with comprehensive analysis including enhancement metrics (PSNR, SSIM, LPIPS, MSE), " \
                   "detection performance (Precision, Recall, F1, mAP), summary quality (BLEU, ROUGE-L), " \
                   "system performance, and overall quality assessment. What would you like to know?"
    
    def get_query_history(self, limit: int = 10) -> List[Dict]:
        """
        Get recent query history.
        
        Args:
            limit: Maximum number of queries to return
            
        Returns:
            List of recent queries and responses
        """
        try:
            return db_manager.get_recent_queries(limit)
        except Exception as e:
            logger.error(f"Error getting query history: {e}")
            return []
    
    def clear_context(self):
        """Clear current context and memory."""
        self.current_context = {}
        self.memory.clear()
        logger.info("Context and memory cleared")
    
    def get_available_queries(self) -> List[str]:
        """Get list of example queries users can ask."""
        return [
            "What is the PSNR of this image?",
            "What objects were detected?",
            "How long did the enhancement take?",
            "What was the original image size?",
            "Show me the summary",
            "What is the SSIM value?",
            "What was the confidence of detected objects?",
            "How was the image enhanced?",
            "What are the enhancement metrics?"
        ]


# Global query agent instance
query_agent = QueryAnsweringAgent()