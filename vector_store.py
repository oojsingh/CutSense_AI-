"""Vector Store and Embedding Engine for CutSense AI Video-RAG."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import requests
from rich.console import Console

from config import Config
from models import VideoScene

console = Console()


class FootageVectorStore:
    """Manages embedding generation, vector indexing, and semantic retrieval of video scenes."""

    def __init__(
        self,
        collection_name: str = "footage_scenes",
        db_path: str | None = None,
        embedding_model: str | None = None,
    ) -> None:
        cfg = Config()
        self.embedding_model = embedding_model or cfg.embedding_model
        self.ollama_url = cfg.ollama_url
        self.db_path = db_path or os.path.join(cfg.temp_dir, "chroma_db")
        os.makedirs(self.db_path, exist_ok=True)

        self._init_chroma(collection_name)

    def _init_chroma(self, collection_name: str) -> None:
        """Initialize ChromaDB client and collection."""
        try:
            import chromadb

            self.client = chromadb.PersistentClient(path=self.db_path)
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self.use_chroma = True
        except Exception as e:
            console.print(f"[yellow]⚠ ChromaDB initialization fallback to in-memory numpy store: {e}[/yellow]")
            self.use_chroma = False
            self._scenes: list[VideoScene] = []
            self._embeddings: list[list[float]] = []

    def get_embedding(self, text: str) -> list[float]:
        """Fetch dense vector embedding from Ollama."""
        text = text.strip()
        if not text:
            text = "empty video frame"
        try:
            resp = requests.post(
                f"{self.ollama_url}/api/embeddings",
                json={"model": self.embedding_model, "prompt": text},
                timeout=30,
            )
            if resp.status_code == 200:
                emb = resp.json().get("embedding", [])
                if emb:
                    return emb
            # Try /api/embed if newer Ollama version
            resp2 = requests.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.embedding_model, "input": text},
                timeout=30,
            )
            if resp2.status_code == 200:
                embeddings = resp2.json().get("embeddings", [])
                if embeddings and len(embeddings) > 0:
                    return embeddings[0]
            raise RuntimeError(f"Embedding API returned status {resp.status_code}: {resp.text}")
        except Exception as e:
            console.print(f"[yellow]⚠ Failed to get embedding from {self.embedding_model}: {e}[/yellow]")
            # Return deterministic pseudo-embedding as fallback so pipeline never crashes
            np.random.seed(abs(hash(text)) % (2**32))
            dummy = np.random.randn(768).tolist()
            return dummy

    def get_embeddings_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Fetch dense vector embeddings for multiple texts using Ollama's /api/embed batch endpoint."""
        if not texts:
            return []
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = [t.strip() if t.strip() else "empty video frame" for t in texts[i : i + batch_size]]
            try:
                resp = requests.post(
                    f"{self.ollama_url}/api/embed",
                    json={"model": self.embedding_model, "input": batch},
                    timeout=60,
                )
                if resp.status_code == 200:
                    embs = resp.json().get("embeddings", [])
                    if embs and len(embs) == len(batch):
                        all_embeddings.extend(embs)
                        continue
            except Exception:
                pass
            # Fallback to single requests if batch endpoint fails
            for text in batch:
                all_embeddings.append(self.get_embedding(text))
        return all_embeddings

    def index_scenes(self, scenes: list[VideoScene]) -> int:
        """Index a list of VideoScene objects into the vector database."""
        if not scenes:
            return 0

        console.print(f"📦 [bold cyan]Indexing {len(scenes)} scenes into Vector Store ({self.embedding_model})...[/bold cyan]")

        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []

        for s in scenes:
            doc = (
                f"Source: {os.path.basename(s.source_file)}. "
                f"Visual: {s.visual_description.strip()}. "
                f"Dialogue: {(s.dialogue or '').strip()}. "
                f"Mood: {(s.mood or '').strip()}."
            )
            doc_id = f"scene_{s.scene_id}_{os.path.basename(s.source_file)}_{s.start_time:.1f}"

            ids.append(doc_id)
            documents.append(doc)
            metadatas.append({
                "scene_id": s.scene_id,
                "source_file": s.source_file,
                "start_time": float(s.start_time),
                "end_time": float(s.end_time),
                "visual_description": s.visual_description or "",
                "dialogue": s.dialogue or "",
                "mood": s.mood or "",
            })

        # Batch embed all scene documents
        embeddings = self.get_embeddings_batch(documents)

        if self.use_chroma:
            # Upsert into ChromaDB
            self.collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
        else:
            self._scenes = scenes
            self._embeddings = embeddings

        console.print(f"   ✨ [green]Indexed {len(scenes)} scenes in Vector DB at {self.db_path}[/green]")
        return len(scenes)

    def retrieve_scenes(
        self,
        query: str,
        top_k: int = 5,
        exclude_scene_ids: set[int] | None = None,
    ) -> list[VideoScene]:
        """Retrieve top-k most semantically relevant scenes for a query, excluding already used scenes."""
        exclude_scene_ids = exclude_scene_ids or set()
        query_emb = self.get_embedding(query)

        results: list[VideoScene] = []

        if self.use_chroma:
            # Query more results if filtering is needed
            n_fetch = min(top_k + len(exclude_scene_ids) + 5, max(self.collection.count(), 1))
            query_res = self.collection.query(
                query_embeddings=[query_emb],
                n_results=n_fetch,
                include=["metadatas", "distances"],
            )

            if query_res and query_res.get("metadatas") and len(query_res["metadatas"]) > 0:
                matched_metas = query_res["metadatas"][0]
                for meta in matched_metas:
                    sid = meta.get("scene_id")
                    if sid in exclude_scene_ids:
                        continue
                    scene = VideoScene(
                        scene_id=meta.get("scene_id"),
                        source_file=meta.get("source_file"),
                        start_time=meta.get("start_time"),
                        end_time=meta.get("end_time"),
                        visual_description=meta.get("visual_description"),
                        dialogue=meta.get("dialogue"),
                        mood=meta.get("mood"),
                    )
                    results.append(scene)
                    if len(results) >= top_k:
                        break
        else:
            # Numpy cosine similarity fallback
            if not self._embeddings:
                return []
            q_vec = np.array(query_emb)
            matrix = np.array(self._embeddings)
            norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q_vec)
            norms[norms == 0] = 1e-10
            sims = np.dot(matrix, q_vec) / norms
            top_indices = np.argsort(sims)[::-1]

            for idx in top_indices:
                scene = self._scenes[idx]
                if scene.scene_id in exclude_scene_ids:
                    continue
                results.append(scene)
                if len(results) >= top_k:
                    break

        return results

    def audit_coverage(
        self,
        script_beats: list[tuple[str, str]],
        distance_threshold: float | None = None,
    ) -> list[dict]:
        """Perform early audit of footage against script beats before planning/rendering.

        Returns a list of dicts for each beat with:
          - 'beat_title': str
          - 'beat_text': str
          - 'best_match': VideoScene | None
          - 'distance': float
          - 'has_match': bool (True if distance <= distance_threshold)
        """
        threshold = distance_threshold if distance_threshold is not None else Config().rag_distance_threshold
        audit_results: list[dict] = []
        if not script_beats:
            return audit_results

        for beat_title, beat_text in script_beats:
            query = f"{beat_title}: {beat_text[:300]}"
            query_emb = self.get_embedding(query)
            best_scene: VideoScene | None = None
            dist = 1.0

            if self.use_chroma:
                count = self.collection.count()
                if count > 0:
                    query_res = self.collection.query(
                        query_embeddings=[query_emb],
                        n_results=1,
                        include=["metadatas", "distances"],
                    )
                    if query_res and query_res.get("metadatas") and len(query_res["metadatas"]) > 0 and query_res["metadatas"][0]:
                        meta = query_res["metadatas"][0][0]
                        dist = float(query_res["distances"][0][0]) if query_res.get("distances") else 0.5
                        best_scene = VideoScene(
                            scene_id=meta.get("scene_id"),
                            source_file=meta.get("source_file"),
                            start_time=meta.get("start_time"),
                            end_time=meta.get("end_time"),
                            visual_description=meta.get("visual_description"),
                            dialogue=meta.get("dialogue"),
                            mood=meta.get("mood"),
                        )
            else:
                if self._embeddings:
                    q_vec = np.array(query_emb)
                    matrix = np.array(self._embeddings)
                    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q_vec)
                    norms[norms == 0] = 1e-10
                    sims = np.dot(matrix, q_vec) / norms
                    best_idx = int(np.argmax(sims))
                    best_scene = self._scenes[best_idx]
                    dist = 1.0 - float(sims[best_idx])

            has_match = (best_scene is not None) and (dist <= threshold)
            audit_results.append({
                "beat_title": beat_title,
                "beat_text": beat_text,
                "best_match": best_scene,
                "distance": dist,
                "has_match": has_match,
            })

        return audit_results

