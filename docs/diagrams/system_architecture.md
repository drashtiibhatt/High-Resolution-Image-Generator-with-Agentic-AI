# System Architecture

## Overview
The system is a modular, agentic AI pipeline for image enhancement, object detection, summary generation, and query answering, built with FastAPI, LangChain, PyTorch, YOLOv8, Llama 3, and SQLite.

## Architecture Diagram (Text Description)
```
[User] --> [FastAPI /enhance Endpoint]
                |
                v
[LangChain Agent] --> [PyTorch ESRGAN] --> [Enhanced Image]
                |                        |
                v                        v
[YOLOv8 Detection] --> [Object Results] --> [SQLite Storage]
                |                        |
                v                        v
[Llama 3 Summary] --> [Summary Output] --> [SQLite Database]
                |
                v
[FastAPI /query Endpoint] --> [LangChain Query Answering]
                |
                v
[User Response]
```

## Components
1. **FastAPI**: Handles image uploads (`/enhance`) and queries (`/query`).
2. **LangChain Agent**: Orchestrates enhancement, detection, summarization, and queries.
3. **PyTorch/ESRGAN**: Enhances images, computes PSNR/SSIM.
4. **YOLOv8**: Detects objects in enhanced images.
5. **Llama 3**: Generates summaries and answers queries.
6. **SQLite**: Stores original/enhanced images, metadata, metrics, objects, and summaries.

## Data Flow
1. User uploads image via FastAPI.
2. LangChain triggers ESRGAN enhancement, saves to SQLite.
3. YOLOv8 detects objects; results stored in SQLite.
4. Llama 3 generates summary; stored in SQLite.
5. User queries via FastAPI; LangChain responds using stored data.