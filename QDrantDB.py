from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Distance, VectorParams

class QDrantDB:
    def __init__(self, collection_name="bugs", vector_size=384, host="localhost", port=6333):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name

        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]
        if collection_name not in collection_names:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )

    def add_bug(self, bug_id, bug_text, vector):
        point = PointStruct(
            id=bug_id,
            vector=vector,
            payload={"text": bug_text}
        )
        self.client.upsert(
            collection_name=self.collection_name,
            points=[point]
        )

    def query_similar(self, query_vector, top_k=3, threshold=None):
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            score_threshold=threshold
        )

        return [
            (hit.payload["text"], hit.score)
            for hit in results.points
        ]