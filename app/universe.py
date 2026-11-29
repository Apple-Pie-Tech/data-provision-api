from __future__ import annotations

from collections import defaultdict

from .schemas import UniverseEdge, UniversePoint, UniverseResponse  # pyright: ignore[reportMissingImports]
from .vector_store import VectorPoint  # pyright: ignore[reportMissingImports]


def assemble_universe_graph(points: list[VectorPoint]) -> UniverseResponse:
    grouped_points: dict[str, list[VectorPoint]] = defaultdict(list)
    for point in points:
        grouped_points[point.label].append(point)

    response_points = [
        UniversePoint(
            id=point.id,
            label=point.label,
            audio_url=point.audio_url,
            is_synthetic=point.is_synthetic,
            is_central=point.is_central,
        )
        for point in points
    ]

    central_ids = sorted({point.id for point in points if point.is_central})

    edges: list[UniverseEdge] = []

    label_central_ids: dict[str, str] = {}
    for label in sorted(grouped_points):
        label_points = grouped_points[label]
        label_centrals = sorted((point for point in label_points if point.is_central), key=lambda item: item.id)
        if label_centrals:
            label_central_ids[label] = label_centrals[0].id

    for label in sorted(grouped_points):
        label_points = grouped_points[label]
        central_id = label_central_ids.get(label)
        if central_id is None:
            continue

        for point in label_points:
            if point.is_central:
                continue
            edges.append(UniverseEdge(source_id=point.id, target_id=central_id))

    edges.extend(_topic_links(points, set(central_ids)))

    return UniverseResponse(points=response_points, edges=edges)


def _topic_links(points: list[VectorPoint], central_ids: set[str]) -> list[UniverseEdge]:
    """Each centroid's links to its nearest topics (ADR-0008), once per pair.

    A link counts only when both ends are centres in this response: a key the
    owner check dropped, or a stale centroid already deleted, is not drawn.
    Replaces linking every centre to every other, which carried no information.
    """
    pairs: set[tuple[str, str]] = set()
    for point in points:
        if point.id not in central_ids:
            continue
        for key in point.related_keys:
            if key != point.id and key in central_ids:
                pairs.add((min(point.id, key), max(point.id, key)))
    return [UniverseEdge(source_id=source, target_id=target) for source, target in sorted(pairs)]


__all__ = ["assemble_universe_graph"]
