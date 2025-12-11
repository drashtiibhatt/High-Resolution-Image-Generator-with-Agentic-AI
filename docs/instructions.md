# Instructions for AI Coding Agent

## Purpose 
This file guides AI coding agents (e.g., Cursor) in building and extending the high-resolution image generator project. Follow these instructions to ensure code aligns with project goals, avoids unwanted changes, and maintains consistency.

## Project Context
- **Goal**: Build an agentic AI system to enhance images, detect objects, generate summaries, answer queries, and provide comprehensive quality metrics across digital art, medical imaging, and satellite imagery.
- **Tech Stack**: LangChain, PyTorch (ESRGAN), YOLOv8, Llama 3 (Hugging Face), FastAPI, OpenCV/Pillow, SQLite, LPIPS, NLTK, ROUGE.
- **Core Workflow**: Enhance image → Calculate metrics → Detect objects → Generate summary → Store comprehensive metrics → Answer queries → Provide metrics analysis.

## Coding Guidelines
1. **Language and Style**:
   - Use Python 3.10+ with PEP 8 conventions.
   - Write modular, well-documented code with docstrings for all functions.
   - Name files and functions descriptively (e.g., `enhance_image`, `detect_objects`).
2. **File Structure**:
   - Place agent logic in `src/agent/`.
   - Place enhancement code in `src/enhancement/`.
   - Place API endpoints in `src/api/`.
   - Place tests in `tests/`.
   - Do not modify `docs/` files unless explicitly instructed.
3. **Dependencies**:
   - **Core Libraries**: `torch`, `ultralytics`, `langchain`, `transformers`, `opencv-python`, `Pillow`, `fastapi`, `sqlite3`, `scikit-image`.
   - **Metrics Libraries**: `lpips`, `nltk`, `rouge-score`, `tqdm`, `numpy`, `matplotlib`.
   - Check `requirements.txt` before adding new dependencies.
   - All metrics libraries are required for comprehensive quality assessment.
4. **AI Behavior**:
   - Do not generate code outside the specified tasks (e.g., avoid adding unrelated features like UI unless requested).
   - Validate inputs (e.g., image formats: PNG, JPEG, DICOM, TIFF) before processing.
   - **Metrics Validation**: Always validate metric calculations and domain thresholds.
   - **Performance Logging**: Log processing times, metric values, and resource usage.
   - **Error Handling**: Provide graceful degradation for metric calculation failures.
   - Log errors to `logs/` directory with timestamps and metric context.

## Task-Specific Instructions

### 1. Image Enhancement with Metrics
- **Implementation**: Use `src/enhancement/esrgan.py` for ESRGAN-based enhancement.
- **Required Metrics**:
  - **PSNR**: Use `skimage.metrics.peak_signal_noise_ratio`
  - **SSIM**: Use `skimage.metrics.structural_similarity`  
  - **LPIPS**: Use `lpips` library with AlexNet backbone
  - **MSE**: Calculate mean squared error
  - **Processing Time**: Track enhancement duration
- **Domain Thresholds**: Implement different targets for medical/art/satellite domains
- **Output**: Enhanced image + comprehensive metrics JSON

### 2. Object Detection with Performance Metrics
- **Implementation**: Use `src/agent/detect.py` with YOLOv8 (`yolov8n.pt`).
- **Required Metrics**:
  - **Precision/Recall**: Calculate from confusion matrix
  - **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
  - **F1 Score**: Harmonic mean of precision and recall
  - **False Positive Rate**: Calculate FPR for domain-specific thresholds
  - **Detection Time**: Track inference duration
- **Domain-Specific**: Different confidence thresholds per domain
- **Output**: JSON with detections + performance metrics

### 3. Summary Generation with Quality Metrics
- **Implementation**: Use `src/agent/summarize.py` with Llama 3 (Hugging Face).
- **Required Metrics**:
  - **BLEU Score**: Use `nltk.translate.bleu_score` with reference summaries
  - **ROUGE-L**: Use `rouge_score` library for longest common subsequence
  - **Length Compliance**: Validate against domain word limits
  - **Domain Relevance**: Calculate terminology accuracy percentage
  - **Generation Time**: Track summary creation duration
- **Domain Requirements**: Medical <300 words, Art <100 words, Satellite <150 words
- **Output**: Summary text + quality metrics JSON

### 4. Query Answering with Context
- **Implementation**: Use `src/agent/query.py` with LangChain's memory.
- **Context Integration**: Reference enhancement results, detection metrics, and summaries
- **Metrics Queries**: Handle metric-specific questions ("What is the PSNR?", "Compare SSIM scores")
- **Output**: Context-aware responses with metric citations

### 5. Metrics Analysis Agent
- **New Implementation**: Create `src/agent/metrics_agent.py`
- **Responsibilities**:
  - Aggregate metrics across all processing stages
  - Apply domain-specific thresholds and validation
  - Generate performance reports and trend analysis
  - Detect quality degradation and alert conditions
  - Provide comparative analysis across images/domains
- **Integration**: Called after each processing pipeline completion

### 6. API Endpoints with Metrics
- **Core Endpoints**: Extend `src/api/main.py` for existing endpoints
  - `/enhance`: Include comprehensive metrics in response
  - `/query`: Support metrics-related queries
- **New Metrics Endpoints**:
  - `GET /metrics/{image_id}`: Detailed metrics for specific image
  - `GET /metrics/dashboard`: System-wide performance dashboard
  - `GET /metrics/compare`: Compare metrics across images/domains
  - `GET /metrics/trends`: Historical performance trends
  - `POST /metrics/analyze`: Batch metrics analysis
- **Requirements**: Ensure async processing with comprehensive error handling

### 7. Database Schema for Metrics
- **Implementation**: Extend `src/storage/database.py`
- **New Tables**: Add comprehensive metrics storage schema
- **Relationships**: Link metrics to images, detections, and summaries
- **Indexing**: Optimize for metrics queries and trend analysis
- **Migration**: Handle schema updates gracefully

## Restrictions
- **Documentation**: Do not modify `README.md`, `requirements.md`, or other `docs/` files unless instructed.
- **Frontend**: Do not add frontend code (e.g., React) unless requested.
- **External APIs**: Avoid external API calls (e.g., GPT-4o) unless approved; use Llama 3 locally.
- **Metrics Libraries**: Only use approved metrics libraries (`lpips`, `nltk`, `rouge-score`).
- **Performance**: Never compromise metric accuracy for speed unless explicitly requested.
- **Domain Separation**: Always respect domain-specific thresholds and requirements.

## Metrics Implementation Guidelines

### Quality Assurance Requirements
1. **Domain-Specific Thresholds**: Always implement different target values for medical/art/satellite domains
2. **Comprehensive Coverage**: Calculate ALL required metrics for each processing stage
3. **Performance Monitoring**: Track processing times and resource usage
4. **Error Handling**: Graceful degradation when metric calculation fails
5. **Storage Efficiency**: Store metrics with proper indexing for fast retrieval

### Validation Requirements
1. **Metric Accuracy**: Validate metric calculations against known benchmarks
2. **Threshold Compliance**: Ensure all metrics meet domain-specific targets
3. **Performance Limits**: Respect processing time constraints per domain
4. **Resource Management**: Monitor memory usage and GPU utilization
5. **Cross-Domain Testing**: Validate metrics across all three domains

### API Response Standards
1. **Comprehensive Data**: Include all relevant metrics in API responses
2. **Error Context**: Provide detailed error messages with metric failures
3. **Performance Info**: Include processing times and resource usage
4. **Domain Context**: Clearly identify domain-specific thresholds used
5. **Historical Data**: Support trend analysis and comparison queries

## Example Tasks

### Task 1: Implement LPIPS Metric
- **Modify**: `src/enhancement/esrgan.py`
- **Add**: LPIPS calculation using `lpips` library
- **Ensure**: Domain-specific thresholds (Medical: <0.05, Art: <0.1, Satellite: <0.15)
- **Test**: Add validation in `tests/test_enhancement_metrics.py`

### Task 2: Add Metrics Dashboard Endpoint
- **Modify**: `src/api/main.py`
- **Create**: `GET /metrics/dashboard` endpoint
- **Call**: `src/agent/metrics_agent.py` for aggregated data
- **Ensure**: Real-time performance data with domain breakdown
- **Test**: Add API test in `tests/test_metrics_api.py`

### Task 3: Implement BLEU/ROUGE-L for Summaries
- **Modify**: `src/agent/summarize.py`
- **Add**: Quality metric calculations with reference summaries
- **Ensure**: Domain-specific targets (Medical: BLEU >0.8, Art: >0.5, Satellite: >0.6)
- **Test**: Add validation in `tests/test_summary_metrics.py`