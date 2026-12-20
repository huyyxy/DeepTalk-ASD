"""Compare InspireFace Pikachu embeddings when a face returns to view."""

import numpy as np


_MAX_COSINE_DISTANCE = 0.48


def is_same_face_by_embedding(embedding1, embedding2) -> bool:
    similarity = np.dot(embedding1, embedding2) / (
        np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
    )
    return bool(1 - similarity < _MAX_COSINE_DISTANCE)
