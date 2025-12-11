# Workflow Flowchart

## Overview
The agent's workflow enhances images, detects objects, generates summaries, and answers queries in a sequential pipeline.

## Flowchart (Text Description)
```
[Start] --> [Receive Image Input]
                |
                v
[Enhance Image (ESRGAN)] --> [Compute PSNR/SSIM]
                |
                v
[Detect Objects (YOLOv8)] --> [Store Results (SQLite)]
                |
                v
[Generate Summary (Llama 3)] --> [Store Summary (SQLite)]
                |
                v
[Receive User Query] --> [Answer Query (LangChain)]
                |
                v
[Return Results to User]
```

## Steps
1. **Image Input**: Receive image via FastAPI `/enhance` endpoint.
2. **Enhancement**: Use ESRGAN to enhance image; compute PSNR/SSIM.
3. **Object Detection**: Run YOLOv8 to detect objects; save results.
4. **Summary Generation**: Use Llama 3 to generate domain-specific summary.
5. **Storage**: Save enhanced image and metadata to SQLite.
6. **Query Answering**: Handle user queries via `/query` endpoint using LangChain.