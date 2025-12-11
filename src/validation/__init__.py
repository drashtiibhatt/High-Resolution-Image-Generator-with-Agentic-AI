"""
Dataset validation and metrics analysis package.

This package provides comprehensive validation tools for assessing
the performance of the High-Resolution Image Generator system against
reference datasets and ground truth data.
"""

from .dataset_metrics import (
    DatasetValidator,
    DatasetMetrics,
    DatasetSample,
    validate_all_datasets
)

__all__ = [
    'DatasetValidator',
    'DatasetMetrics', 
    'DatasetSample',
    'validate_all_datasets'
]