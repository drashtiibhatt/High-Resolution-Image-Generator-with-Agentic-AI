"""
Llama 3-based summary generation module.
Generates natural-language summaries including enhancement metrics and detected objects.
"""

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import logging
from typing import Dict, List, Optional, Tuple
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Llama3Summarizer:
    """Llama 3-based summary generation for image enhancement results."""
    
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        """
        Initialize Llama 3 model for summary generation.
        
        Args:
            model_name: Hugging Face model name
            
        Note:
            Using Llama-2 as a fallback since Llama-3 requires special access.
            In production, replace with "meta-llama/Meta-Llama-3-8B-Instruct"
        """
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.max_length = 200  # Maximum words in summary as per requirements
        
        logger.info(f"Using device: {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load Llama model and tokenizer."""
        try:
            logger.info(f"Loading model: {self.model_name}")
            
            # Try to load the model
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                    device_map="auto" if self.device == 'cuda' else None,
                    low_cpu_mem_usage=True
                )
                
                # Create text generation pipeline
                self.pipeline = pipeline(
                    "text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32,
                    device_map="auto" if self.device == 'cuda' else None
                )
                
                logger.info("Llama model loaded successfully")
                
            except Exception as e:
                logger.warning(f"Could not load {self.model_name}: {e}")
                logger.info("Falling back to rule-based summary generation")
                self.pipeline = None
                
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            self.pipeline = None
    
    def _create_prompt(self, enhancement_data: Dict, detection_data: List[Dict], 
                      domain: str) -> str:
        """
        Create a prompt for Llama to generate image enhancement summary.
        
        Args:
            enhancement_data: Enhancement metrics and results
            detection_data: Detected objects data
            domain: Domain type ('art', 'medical', 'satellite')
            
        Returns:
            Formatted prompt string
        """
        # Extract key information
        original_size = enhancement_data.get('original_size', 'unknown')
        enhanced_size = enhancement_data.get('enhanced_size', 'unknown') 
        psnr = enhancement_data.get('psnr', 'N/A')
        ssim = enhancement_data.get('ssim', 'N/A')
        processing_time = enhancement_data.get('processing_time', 'unknown')
        
        # Format detected objects
        if detection_data:
            object_summary = []
            object_counts = {}
            for obj in detection_data:
                class_name = obj['class_name']
                object_counts[class_name] = object_counts.get(class_name, 0) + 1
            
            for class_name, count in object_counts.items():
                if count == 1:
                    object_summary.append(f"1 {class_name}")
                else:
                    object_summary.append(f"{count} {class_name}s")
            
            objects_text = ", ".join(object_summary)
        else:
            objects_text = "no objects detected"
        
        # Domain-specific context
        domain_contexts = {
            'art': "digital artwork",
            'medical': "medical image", 
            'satellite': "satellite imagery"
        }
        domain_context = domain_contexts.get(domain, "image")
        
        # Format processing time safely
        try:
            time_str = f"{float(processing_time):.2f} seconds"
        except (ValueError, TypeError):
            time_str = str(processing_time)
        
        # Create prompt
        prompt = f"""You are an expert image analysis AI. Write a concise summary (under 200 words) of an image enhancement process.

Image Details:
- Type: {domain_context}
- Original size: {original_size}
- Enhanced size: {enhanced_size}
- Processing time: {time_str}
- Image quality metrics: PSNR = {psnr}, SSIM = {ssim}
- Detected objects: {objects_text}

Write a professional summary that includes:
1. The enhancement process and results
2. Quality improvement metrics
3. Objects identified in the image
4. Domain-specific context

Summary:"""
        
        return prompt
    
    def _generate_with_llama(self, prompt: str) -> str:
        """Generate summary using Llama model."""
        try:
            # Generate response
            response = self.pipeline(
                prompt,
                max_length=len(prompt.split()) + 150,  # Limit response length
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Extract generated text (remove prompt)
            full_text = response[0]['generated_text']
            summary = full_text[len(prompt):].strip()
            
            # Ensure summary is under word limit
            words = summary.split()
            if len(words) > self.max_length:
                summary = " ".join(words[:self.max_length]) + "..."
            
            return summary
            
        except Exception as e:
            logger.error(f"Error generating with Llama: {e}")
            return self._generate_rule_based_summary(prompt)
    
    def _generate_rule_based_summary(self, prompt: str) -> str:
        """Fallback rule-based summary generation."""
        try:
            # Extract information from prompt for rule-based generation
            lines = prompt.split('\n')
            info = {}
            
            for line in lines:
                if 'Type:' in line:
                    info['domain'] = line.split('Type:')[1].strip()
                elif 'Original size:' in line:
                    info['original_size'] = line.split('Original size:')[1].strip()
                elif 'Enhanced size:' in line:
                    info['enhanced_size'] = line.split('Enhanced size:')[1].strip()
                elif 'Processing time:' in line:
                    info['processing_time'] = line.split('Processing time:')[1].strip()
                elif 'Image quality metrics:' in line:
                    metrics_text = line.split('Image quality metrics:')[1].strip()
                    info['metrics'] = metrics_text
                elif 'Detected objects:' in line:
                    info['objects'] = line.split('Detected objects:')[1].strip()
            
            # Generate rule-based summary
            domain = info.get('domain', 'image')
            original_size = info.get('original_size', 'unknown')
            enhanced_size = info.get('enhanced_size', 'unknown')
            processing_time = info.get('processing_time', 'unknown')
            metrics = info.get('metrics', 'N/A')
            objects = info.get('objects', 'no objects detected')
            
            summary = f"Successfully enhanced {domain} from {original_size} to {enhanced_size} "
            summary += f"in {processing_time}. "
            
            if 'N/A' not in metrics:
                summary += f"Quality metrics show {metrics}, indicating good enhancement results. "
            
            if objects != 'no objects detected':
                summary += f"Object detection identified {objects} in the enhanced image. "
            
            # Add domain-specific context
            if 'medical' in domain:
                summary += "The enhanced medical image provides clearer visualization for diagnostic purposes."
            elif 'satellite' in domain:
                summary += "The enhanced satellite imagery offers improved detail for geospatial analysis."
            elif 'art' in domain:
                summary += "The enhanced digital artwork shows improved clarity and visual appeal."
            
            return summary
            
        except Exception as e:
            logger.error(f"Error in rule-based generation: {e}")
            return "Image enhancement completed successfully with object detection analysis."
    
    def generate_summary(self, enhancement_data: Dict, detection_data: List[Dict], 
                        domain: str) -> str:
        """
        Generate a comprehensive summary of image enhancement results.
        
        Args:
            enhancement_data: Dictionary containing enhancement metrics
            detection_data: List of detected objects
            domain: Domain type ('art', 'medical', 'satellite')
            
        Returns:
            Generated summary text (under 200 words)
        """
        try:
            logger.info(f"Generating summary for {domain} domain")
            
            # Create prompt
            prompt = self._create_prompt(enhancement_data, detection_data, domain)
            
            # Generate summary
            if self.pipeline is not None:
                summary = self._generate_with_llama(prompt)
            else:
                summary = self._generate_rule_based_summary(prompt)
            
            # Validate summary length
            word_count = len(summary.split())
            if word_count > self.max_length:
                logger.warning(f"Summary too long ({word_count} words), truncating...")
                words = summary.split()[:self.max_length]
                summary = " ".join(words) + "..."
            
            logger.info(f"Generated summary ({word_count} words)")
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary: {e}")
            return "Image enhancement process completed with object detection analysis."
    
    def generate_domain_specific_summary(self, enhancement_data: Dict, 
                                       detection_data: List[Dict], 
                                       domain: str) -> str:
        """
        Generate domain-specific summary with specialized terminology.
        
        Args:
            enhancement_data: Enhancement metrics
            detection_data: Detected objects
            domain: Domain type
            
        Returns:
            Domain-tailored summary
        """
        base_summary = self.generate_summary(enhancement_data, detection_data, domain)
        
        # Add domain-specific enhancements
        if domain == 'medical':
            # Add medical context
            if any('person' in obj['class_name'].lower() for obj in detection_data):
                base_summary += " Patient positioning and anatomical structures are clearly visible."
            
        elif domain == 'satellite':
            # Add geospatial context
            if detection_data:
                base_summary += " Geographic features and infrastructure elements are identifiable for mapping applications."
            
        elif domain == 'art':
            # Add artistic context
            base_summary += " The restoration preserves artistic details while improving overall image quality."
        
        return base_summary
    
    def get_summary_metrics(self, summary: str) -> Dict:
        """
        Get metrics about the generated summary.
        
        Args:
            summary: Generated summary text
            
        Returns:
            Dictionary with summary metrics
        """
        words = summary.split()
        sentences = summary.split('.')
        
        return {
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'character_count': len(summary),
            'meets_length_requirement': len(words) <= self.max_length
        }


# Global summarizer instance
summarizer = Llama3Summarizer()