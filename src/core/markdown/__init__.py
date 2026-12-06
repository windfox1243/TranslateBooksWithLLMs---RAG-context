"""Markdown support: structure-preserving segmentation and chunk codec."""

from .chunks import ChunkPlan, decode_chunk, group_chunks, plan_chunk
from .segmenter import Segment, rebuild, segment_markdown, segments_of

__all__ = [
    "Segment", "segment_markdown", "rebuild", "segments_of",
    "ChunkPlan", "plan_chunk", "decode_chunk", "group_chunks",
]
