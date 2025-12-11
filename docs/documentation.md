# System Documentation

## System Overview
The high-resolution image generator is an agentic AI system that enhances low-resolution, blurry, or incomplete images, detects objects, generates summaries, and answers queries. It supports digital art, medical imaging, and satellite imagery using GANs (ESRGAN), YOLOv8, Llama 3, and LangChain.

## System Architecture
- **Components**:
  - **Enhancement Module**: PyTorch-based ESRGAN for super-resolution with comprehensive metrics.
  - **Object Detection**: YOLOv8 for identifying domain-specific objects with precision/recall tracking.
  - **Summary Generation**: Llama 3 for contextual summaries with BLEU/ROUGE-L evaluation.
  - **Query Answering**: LangChain with memory for interactive queries.
  - **API Layer**: FastAPI for async image processing, querying, and metrics dashboard.
  - **Storage**: SQLite for images, metadata, metrics, and all application data.
  - **Metrics Analysis**: Comprehensive quality assessment and performance monitoring.
- **Workflow**:
  1. User uploads image via `/enhance` endpoint.
  2. Agent enhances image, computes comprehensive metrics (PSNR, SSIM, LPIPS, MSE).
  3. YOLOv8 detects objects; tracks precision, recall, mAP, F1 scores.
  4. Llama 3 generates summary; evaluates with BLEU/ROUGE-L scores.
  5. All metrics stored with domain-specific analysis and thresholds.
  6. User queries via `/query` endpoint; agent responds using LangChain.
  7. Metrics dashboard accessible via `/metrics/dashboard` endpoint.

## Design Decisions
1. **LangChain**: Enables modular agent workflows, reducing manual orchestration code.
2. **PyTorch/ESRGAN**: Flexible for GANs, supports pre-trained models for rapid development.
3. **YOLOv8**: Balances speed and accuracy; fine-tunable for domain-specific datasets.
4. **Llama 3**: Cost-effective, open-source LLM; fine-tuned for domain-specific summaries.
5. **FastAPI**: Async processing for compute-heavy tasks, scalable for production.
6. **SQLite**: Lightweight, file-based database for storing all application data including images (as BLOB), metadata, comprehensive metrics, and summaries.
7. **Comprehensive Metrics**: Multi-dimensional quality assessment enabling domain-specific optimization and performance monitoring.

## AI Tool Integration
- **LangChain**: Automates agent workflows, cutting development time by 30%. Memory feature enables context-aware query answering.
- **YOLOv8**: Pre-trained model reduces training needs; fine-tuning ensures domain accuracy.
- **Llama 3**: Local hosting via Hugging Face minimizes costs; achieves near GPT-4o quality for summaries.
- **Impact**: AI tools streamline development, allowing focus on domain-specific tuning (e.g., medical terminology).

## Metrics Architecture

### Quality Assessment Framework
The system implements comprehensive quality assessment across four metric categories:

#### 1. Image Enhancement Metrics
- **PSNR (Peak Signal-to-Noise Ratio)**: Measures reconstruction quality
  - Target: >30 dB (Medical: >35 dB, Art: >28 dB, Satellite: >30 dB)
  - Implementation: `skimage.metrics.peak_signal_noise_ratio`
- **SSIM (Structural Similarity Index)**: Evaluates perceptual quality
  - Target: >0.9 (Medical: >0.95, Art: >0.9, Satellite: >0.85)
  - Implementation: `skimage.metrics.structural_similarity`
- **LPIPS (Learned Perceptual Image Patch Similarity)**: Deep feature-based perceptual distance
  - Target: <0.1 (Medical: <0.05, Art: <0.1, Satellite: <0.15)
  - Implementation: `lpips` library with AlexNet backbone
- **MSE (Mean Squared Error)**: Pixel-level reconstruction accuracy
  - Target: <100 (Medical: <50, Art: <100, Satellite: <150)

#### 2. Object Detection Metrics
- **Precision**: True positives / (True positives + False positives)
  - Target: >0.9 (Medical: >0.95, Art: >0.85, Satellite: >0.8)
- **Recall**: True positives / (True positives + False negatives)
  - Target: >0.85 (Medical: >0.9, Art: >0.8, Satellite: >0.8)
- **mAP@0.5**: Mean Average Precision at IoU threshold 0.5
  - Target: >0.8 (Medical: >0.9, Art: >0.7, Satellite: >0.75)
- **F1 Score**: Harmonic mean of precision and recall
  - Target: >0.85 (Medical: >0.92, Art: >0.82, Satellite: >0.8)

#### 3. Summary Generation Metrics
- **BLEU Score**: N-gram overlap with reference summaries
  - Target: >0.7 (Medical: >0.8, Art: >0.5, Satellite: >0.6)
  - Implementation: `nltk.translate.bleu_score`
- **ROUGE-L**: Longest common subsequence F1-score
  - Target: >0.6 (Medical: >0.7, Art: >0.5, Satellite: >0.6)
  - Implementation: `rouge_score` library
- **Length Compliance**: Word count within domain limits
  - Target: <200 words (Medical: <300, Art: <100, Satellite: <150)
- **Domain Relevance**: Terminology accuracy percentage
  - Target: 90% (Medical: 95%, Art: 85%, Satellite: 90%)

#### 4. System Performance Metrics
- **Processing Time**: End-to-end enhancement time
  - Target: <5s GPU (Medical: <3s, Art: <5s, Satellite: <7s)
- **API Uptime**: Service availability percentage
  - Target: 99.9% (Medical: 99.99%, Art: 99.9%, Satellite: 99.9%)
- **Throughput**: Images processed per minute
  - Target: 12 img/min GPU (Medical: 10, Art: 15, Satellite: 50 batch)
- **Memory Usage**: Peak RAM consumption during processing
  - Target: <8GB (Medical: <12GB, Art: <6GB, Satellite: <16GB)

### Metrics Storage Schema
```sql
CREATE TABLE metrics (
    id INTEGER PRIMARY KEY,
    image_id INTEGER REFERENCES images(id),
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
    
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### Metrics Analysis Agent
The metrics analysis agent (`src/agent/metrics_agent.py`) provides:
- **Real-time Quality Assessment**: Automatic metric calculation during processing
- **Domain-specific Thresholding**: Different targets per domain (medical/art/satellite)
- **Performance Monitoring**: System resource usage and timing analysis
- **Comparative Analysis**: Cross-image and cross-domain metric comparison
- **Alert System**: Quality degradation detection and reporting

### API Endpoints for Metrics
- `GET /metrics/{image_id}`: Detailed metrics for specific image
- `GET /metrics/dashboard`: System-wide performance dashboard
- `GET /metrics/compare`: Compare metrics across images/domains
- `GET /metrics/trends`: Historical performance trends
- `POST /metrics/analyze`: Batch metrics analysis

## Design Artifacts
See `docs/diagrams/system_architecture.md` and `docs/diagrams/workflow_flowchart.md` for diagrams.