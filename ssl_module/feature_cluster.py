"""
Feature Clusterer
=================
Unsupervised clustering of DINOv2 embeddings using FAISS.
Discovers crowd density regimes without labels.
"""

import numpy as np
from typing import Optional, Dict, Any, Tuple, List
from loguru import logger


class FeatureClusterer:
    """
    FAISS-based clustering of self-supervised feature embeddings.
    
    Groups similar crowd scene embeddings to discover latent density
    regimes (e.g., sparse / moderate / dense / stampede-risk).
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        faiss_cfg = cfg.get("faiss", {})
        self.index_type = faiss_cfg.get("index_type", "IVFFlat")
        self.nlist = faiss_cfg.get("nlist", 100)
        self.nprobe = faiss_cfg.get("nprobe", 10)
        self.n_clusters = cfg.get("n_clusters", 5)
        self.embedding_dim = cfg.get("embedding_dim", 384)

        self._faiss = None
        self._index = None
        self._kmeans = None
        self._is_trained = False
        self._stored_embeddings: List[np.ndarray] = []

        self._try_import_faiss()
        logger.info(
            f"FeatureClusterer initialized: {self.index_type}, "
            f"nlist={self.nlist}, clusters={self.n_clusters}"
        )

    def _try_import_faiss(self):
        """Lazy import of FAISS — falls back to sklearn if unavailable."""
        try:
            import faiss
            self._faiss = faiss
        except ImportError:
            logger.warning("FAISS not installed, will use sklearn KMeans fallback")
            self._faiss = None

    def fit(self, embeddings: np.ndarray) -> "FeatureClusterer":
        """
        Fit the clustering model on a collection of embeddings.

        Args:
            embeddings: (N, D) float32 array of feature embeddings.

        Returns:
            self for chaining.
        """
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        N, D = embeddings.shape
        self.embedding_dim = D

        if self._faiss is not None:
            self._fit_faiss(embeddings, N, D)
        else:
            self._fit_sklearn(embeddings)

        self._is_trained = True
        logger.info(f"Clusterer trained on {N} embeddings (dim={D})")
        return self

    def _fit_faiss(self, embeddings: np.ndarray, N: int, D: int):
        """Build FAISS index with KMeans centroids."""
        faiss = self._faiss

        # KMeans for cluster centroids
        kmeans = faiss.Kmeans(D, self.n_clusters, niter=20, verbose=False, gpu=False)
        kmeans.train(embeddings)
        self._kmeans = kmeans

        # Build search index
        effective_nlist = min(self.nlist, N // 10 + 1)
        if self.index_type == "IVFFlat" and N >= effective_nlist:
            quantizer = faiss.IndexFlatL2(D)
            self._index = faiss.IndexIVFFlat(quantizer, D, effective_nlist)
            self._index.train(embeddings)
            self._index.nprobe = min(self.nprobe, effective_nlist)
        else:
            self._index = faiss.IndexFlatL2(D)

        self._index.add(embeddings)
        self._stored_embeddings = [embeddings]

    def _fit_sklearn(self, embeddings: np.ndarray):
        """Fallback clustering with sklearn."""
        from sklearn.cluster import MiniBatchKMeans

        self._kmeans = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            batch_size=min(1024, len(embeddings)),
            n_init=3,
        )
        self._kmeans.fit(embeddings)

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Assign cluster labels to new embeddings.

        Args:
            embeddings: (N, D) float32 array.

        Returns:
            (N,) array of integer cluster labels.
        """
        if not self._is_trained:
            raise RuntimeError("Clusterer not trained. Call fit() first.")

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        if self._faiss is not None:
            centroids = self._kmeans.centroids  # (K, D)
            # Assign to nearest centroid
            index = self._faiss.IndexFlatL2(centroids.shape[1])
            index.add(centroids)
            _, labels = index.search(embeddings, 1)
            return labels.ravel()
        else:
            return self._kmeans.predict(embeddings)

    def predict_single(self, embedding: np.ndarray) -> int:
        """Assign a single embedding to a cluster."""
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, -1)
        return int(self.predict(embedding)[0])

    def add_embeddings(self, embeddings: np.ndarray):
        """Incrementally add embeddings to the search index."""
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        if self._index is not None:
            self._index.add(embeddings)
        self._stored_embeddings.append(embeddings)

    def search_similar(
        self, query: np.ndarray, k: int = 5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find k-nearest embeddings to the query.

        Returns:
            (distances, indices) arrays, each of shape (N_query, k).
        """
        if self._index is None:
            raise RuntimeError("No FAISS index built. Call fit() first.")

        query = np.ascontiguousarray(query, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)

        return self._index.search(query, k)

    def get_centroids(self) -> np.ndarray:
        """Return cluster centroids as (K, D) array."""
        if self._faiss is not None and self._kmeans is not None:
            return self._kmeans.centroids.copy()
        elif self._kmeans is not None:
            return self._kmeans.cluster_centers_.copy()
        raise RuntimeError("Clusterer not trained.")

    @property
    def is_trained(self) -> bool:
        return self._is_trained
