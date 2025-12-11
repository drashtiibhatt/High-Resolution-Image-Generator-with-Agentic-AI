# Testing Documentation

## Testing Approach
The system is validated through comprehensive unit, integration, and end-to-end tests to ensure functionality across image enhancement, object detection, summary generation, query answering, and metrics analysis. Tests cover dynamic inputs (PNG, JPEG, DICOM, TIFF), comprehensive quality metrics validation, and edge cases (corrupted images, invalid queries, performance degradation). All tests include domain-specific metric thresholds and cross-domain comparative analysis.

## Test Cases
1. **Image Enhancement Metrics**:
   - **Input**: Low-res PNG (64x64), blurry JPEG, incomplete DICOM.
   - **Expected**: Enhanced image with comprehensive metrics validation:
     - PSNR > domain thresholds (Medical: >35dB, Art: >28dB, Satellite: >30dB)
     - SSIM > domain thresholds (Medical: >0.95, Art: >0.9, Satellite: >0.85)
     - LPIPS < domain thresholds (Medical: <0.05, Art: <0.1, Satellite: <0.15)
     - MSE < domain thresholds (Medical: <50, Art: <100, Satellite: <150)
     - Processing time < domain limits (Medical: <3s, Art: <5s, Satellite: <7s)
   - **Test**: `tests/test_enhancement_metrics.py` validates all enhancement metrics.

2. **Object Detection Metrics**:
   - **Input**: Enhanced images (art: landscape, medical: MRI, satellite: terrain).
   - **Expected**: Detection performance meeting domain targets:
     - Precision > domain thresholds (Medical: >0.95, Art: >0.85, Satellite: >0.8)
     - Recall > domain thresholds (Medical: >0.9, Art: >0.8, Satellite: >0.8)
     - mAP@0.5 > domain thresholds (Medical: >0.9, Art: >0.7, Satellite: >0.75)
     - F1 Score > domain thresholds (Medical: >0.92, Art: >0.82, Satellite: >0.8)
     - Detection time < domain limits (Medical: <0.5s, Art: <1s, Satellite: <2s)
     - False Positive Rate < thresholds (Medical: <0.01, Art: <0.1, Satellite: <0.05)
   - **Test**: `tests/test_detection_metrics.py` validates detection performance metrics.

3. **Summary Generation Metrics**:
   - **Input**: Enhancement metrics and detection results.
   - **Expected**: Summary quality meeting domain standards:
     - BLEU Score > domain thresholds (Medical: >0.8, Art: >0.5, Satellite: >0.6)
     - ROUGE-L > domain thresholds (Medical: >0.7, Art: >0.5, Satellite: >0.6)
     - Length compliance (Medical: <300 words, Art: <100 words, Satellite: <150 words)
     - Domain relevance > thresholds (Medical: 95%, Art: 85%, Satellite: 90%)
     - Generation time < domain limits (Medical: <1s, Art: <2s, Satellite: <2s)
   - **Test**: `tests/test_summary_metrics.py` validates summary quality metrics.

4. **System Performance Metrics**:
   - **Input**: Various workloads and concurrent requests.
   - **Expected**: System performance within operational limits:
     - API Uptime > domain thresholds (Medical: 99.99%, Art: 99.9%, Satellite: 99.9%)
     - Throughput targets (Medical: 10 img/min, Art: 15 img/min, Satellite: 50 img/min batch)
     - Response time < domain limits (Medical: <1s, Art: <2s, Satellite: <3s)
     - Memory usage < thresholds (Medical: <12GB, Art: <6GB, Satellite: <16GB)
     - Error rate < thresholds (Medical: <0.001, Art: <0.02, Satellite: <0.01)
   - **Test**: `tests/test_system_metrics.py` validates system performance metrics.

5. **Query Answering**:
   - **Input**: Queries like "What is the PSNR?", "List detected objects", "Compare SSIM scores".
   - **Expected**: Accurate, context-aware responses with metric details.
   - **Test**: `tests/test_query.py` validates responses against results.

6. **Metrics API Endpoints**:
   - **Input**: Requests to metrics endpoints with various parameters.
   - **Expected**: Proper JSON responses with comprehensive metric data:
     - `GET /metrics/{image_id}`: Complete metrics for specific image
     - `GET /metrics/dashboard`: System-wide performance dashboard
     - `GET /metrics/compare`: Cross-image/domain comparisons
     - `GET /metrics/trends`: Historical performance data
   - **Test**: `tests/test_metrics_api.py` validates metrics API functionality.

7. **Legacy API Endpoints**:
   - **Input**: Upload valid/invalid images to `/enhance`; query via `/query`.
   - **Expected**: 200 OK for valid inputs, 400/500 for errors.
   - **Test**: `tests/test_api.py` uses FastAPI TestClient.

## Validation Metrics

### Image Enhancement Validation
- **PSNR**: Computed via `skimage.metrics.peak_signal_noise_ratio`
- **SSIM**: Computed via `skimage.metrics.structural_similarity`
- **LPIPS**: Computed via `lpips` library with AlexNet backbone
- **MSE**: Mean squared error between original and enhanced images
- **Processing Time**: GPU/CPU enhancement timing analysis

### Object Detection Validation
- **Precision/Recall**: YOLOv8 performance on domain-specific test datasets
- **mAP Calculation**: Mean Average Precision at IoU threshold 0.5
- **F1 Score**: Harmonic mean of precision and recall
- **False Positive Analysis**: Rate calculation and domain-specific thresholding
- **Detection Speed**: Inference time measurement per image

### Summary Generation Validation
- **BLEU Score**: N-gram overlap using `nltk.translate.bleu_score`
- **ROUGE-L**: Longest common subsequence F1-score using `rouge_score`
- **Length Compliance**: Word count validation against domain limits
- **Domain Relevance**: Terminology accuracy percentage calculation
- **Coherence Scoring**: Automated readability and context analysis

### System Performance Validation
- **API Uptime**: Service availability monitoring with health checks
- **Throughput Testing**: Load testing with concurrent image processing
- **Response Time**: End-to-end latency measurement
- **Memory Profiling**: Peak RAM usage during processing cycles
- **Error Rate Tracking**: Failed request percentage over time windows

### Cross-Domain Validation
- **Domain-Specific Thresholds**: Separate validation criteria for medical/art/satellite
- **Comparative Analysis**: Performance benchmarking across domains
- **Quality Degradation Detection**: Alert thresholds for metric drops
- **Historical Trend Analysis**: Performance tracking over time

## Edge Cases

### Image Processing Edge Cases
- **Corrupted images**: Return 400 error with detailed message and suggested fixes
- **Unsupported formats**: Graceful handling with format conversion suggestions
- **Large images (>10MB)**: Automatic downscaling with dimension preservation
- **Low-quality inputs**: Minimum resolution requirements and quality warnings
- **DICOM metadata issues**: Fallback processing with metadata validation

### Metrics Calculation Edge Cases
- **Division by zero**: Safe metric calculation with fallback values
- **Extreme metric values**: Outlier detection and capping mechanisms
- **Missing reference data**: Graceful degradation for comparative metrics
- **GPU memory overflow**: Automatic batch size reduction and CPU fallback
- **Model loading failures**: Fallback to alternative models or basic processing

### API Edge Cases
- **Invalid queries**: Return structured error with query suggestions
- **Concurrent request limits**: Queue management and rate limiting
- **Database connection failures**: Automatic retry logic with exponential backoff
- **Metrics service unavailable**: Cached responses and degraded mode operation
- **Authentication failures**: Proper error handling with security logging

### Performance Edge Cases
- **Memory exhaustion**: Graceful cleanup and resource management
- **Processing timeouts**: Configurable limits with partial result return
- **Storage capacity limits**: Automatic cleanup of old data
- **Network connectivity issues**: Offline mode capabilities
- **Model inference failures**: Fallback processing chains

## Test Execution

### Basic Test Execution
```bash
# Run all tests
pytest tests/

# Run specific test categories
pytest tests/test_enhancement_metrics.py  # Enhancement metrics
pytest tests/test_detection_metrics.py    # Detection metrics
pytest tests/test_summary_metrics.py      # Summary metrics
pytest tests/test_system_metrics.py       # System performance
pytest tests/test_metrics_api.py          # Metrics API endpoints
```

### Performance Testing
```bash
# Load testing with metrics validation
pytest tests/test_load_performance.py --maxfail=1

# Memory usage profiling
python -m pytest tests/test_memory_metrics.py --profile

# GPU performance testing (if available)
pytest tests/test_gpu_metrics.py --gpu-enabled
```

### Domain-Specific Testing
```bash
# Test specific domains
pytest tests/ -k "medical"    # Medical imaging tests
pytest tests/ -k "art"        # Digital art tests  
pytest tests/ -k "satellite"  # Satellite imagery tests

# Cross-domain comparison tests
pytest tests/test_domain_comparison.py
```

### Continuous Integration
```bash
# Full test suite with coverage
pytest tests/ --cov=src --cov-report=html --cov-fail-under=85

# Generate metrics report
python scripts/generate_test_metrics_report.py

# Validate all metrics thresholds
pytest tests/test_threshold_validation.py --strict
```

### Test Data Requirements
- Sample images for each domain (medical DICOM, art PNG/JPEG, satellite TIFF)
- Reference metrics for validation baselines
- Ground truth labels for object detection testing
- Reference summaries for BLEU/ROUGE-L scoring
- Performance benchmarks for system validation