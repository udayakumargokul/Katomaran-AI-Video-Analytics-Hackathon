import numpy as np
import pytest

from vcount.recognition import Gallery


def test_gallery_matching_and_threshold():
    gallery = Gallery(threshold=0.4, max_per_id=4)
    assert gallery.match(np.random.randn(512))[0] is None

    # Base embedding (unit length)
    v1 = np.random.randn(512).astype(np.float32)
    v1 /= np.linalg.norm(v1)
    gallery.add(face_id=1, emb=v1)

    # Identical query should match face_id 1 with sim ~ 1.0
    best_id, sim = gallery.match(v1)
    assert best_id == 1
    assert sim == pytest.approx(1.0, abs=1e-4)

    # Orthogonal embedding should fail threshold
    v2 = np.random.randn(512).astype(np.float32)
    v2 -= (v2 @ v1) * v1
    v2 /= np.linalg.norm(v2)
    best_id, sim = gallery.match(v2)
    assert best_id is None
    assert abs(sim) < 0.1

    # Adding second face
    gallery.add(face_id=2, emb=v2)
    best_id, sim = gallery.match(v2)
    assert best_id == 2


def test_gallery_capacity():
    gallery = Gallery(threshold=0.4, max_per_id=3)
    base = np.zeros(512, dtype=np.float32)
    base[0] = 1.0
    gallery.add(1, base)

    # Add 5 more embeddings
    for i in range(1, 6):
        vec = np.zeros(512, dtype=np.float32)
        vec[0] = 0.9
        vec[i] = np.sqrt(1 - 0.9**2)
        gallery.add(1, vec)

    # Registration embedding (base) must still be preserved at index 0
    assert len(gallery.embs[1]) == 3
    assert np.array_equal(gallery.embs[1][0], base)
