import chromadb
import json
from ui_aloha.act.gui_agent.planner.trajectory_manager import TrajectoryManager
from sentence_transformers import SentenceTransformer
import os
from typing import Any


class ExperienceTable:
    def __init__(
        self,
        trajectory_manager: TrajectoryManager,
        db_path: str = "./chromadb",
        skill_dir: str = "./skill_data",
        embed_model: str = "Qwen/Qwen3-Embedding-0.6B",
        top_k: int = 3,
        distance_threshold: float = 0.8,
    ):
        self.trajectory_manager = trajectory_manager
        self.client = chromadb.PersistentClient(path=db_path)
        self.skill_collection = self.client.get_or_create_collection(name="skill_table")
        # Three-route collections for action retrieval.
        self.action_main_collection = self.client.get_or_create_collection(name="action_main_table")
        self.action_subtask_collection = self.client.get_or_create_collection(name="action_subtask_table")
        self.action_observation_collection = self.client.get_or_create_collection(name="action_observation_table")
        self.embed_model = SentenceTransformer(embed_model)
        self.top_k = top_k
        self.distance_threshold = distance_threshold
        self.skill_dir = skill_dir

    def _upsert_collection(self, collection, item_id: str, text: str, metadata: dict):
        embedding = self.embed_model.encode(text, normalize_embeddings=True).tolist()
        try:
            collection.upsert(
                ids=[item_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[metadata],
            )
        except Exception:
            collection.add(
                ids=[item_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[metadata],
            )

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        # For cosine distance in [0, 2], 1 - distance is a practical similarity proxy.
        return 1.0 - float(distance)

    def _query_route(self, collection, text: str, n_results: int) -> dict[str, dict[str, Any]]:
        if not text:
            return {}
        q_emb = self.embed_model.encode([text], normalize_embeddings=True).tolist()
        results = collection.query(
            query_embeddings=q_emb,
            n_results=n_results,
            include=["metadatas", "distances"],
        )

        route_hits: dict[str, dict[str, Any]] = {}
        metadatas = results.get("metadatas", [[]])
        distances = results.get("distances", [[]])
        if not metadatas or not distances:
            return route_hits

        for metadata, distance in zip(metadatas[0], distances[0]):
            if distance > self.distance_threshold:
                continue
            if not metadata:
                continue
            example_id = metadata.get("example_id")
            if not example_id:
                trace_name = metadata.get("trace_name", "")
                step_idx = metadata.get("step_idx", "")
                example_id = f"{trace_name}::step_{step_idx}"
            route_hits[example_id] = {
                "similarity": self._distance_to_similarity(distance),
                "metadata": metadata,
            }
        return route_hits
    
    def _load_skill_data(self, skill_data_name: str):
        candidate_paths = [
            skill_data_name,
            os.path.join(self.skill_dir, skill_data_name),
            os.path.join(self.skill_dir, f"{skill_data_name}.json"),
        ]

        for path in candidate_paths:
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    return None
        return None

    def add_skill(self, skill_data_name: str):
        skill_data = self._load_skill_data(skill_data_name)
        if skill_data is None:
            print(f"No skill data found for: {skill_data_name}")
            return
        if "embedding_text" not in skill_data or "skill_name" not in skill_data:
            print(f"Skill data missing required fields: {skill_data_name}")
            return
        skill_data['parameters'] = json.dumps(skill_data.get('parameters', {}), ensure_ascii=False)
        embbeding = self.embed_model.encode(
            skill_data["embedding_text"],
            normalize_embeddings=True,
        ).tolist()
        skill_id = skill_data["skill_name"]
        try:
            self.skill_collection.upsert(
                ids=[skill_id],
                embeddings=[embbeding],
                documents=[skill_data["embedding_text"]],
                metadatas=[skill_data],
            )
        except Exception:
            self.skill_collection.add(
                ids=[skill_id],
                embeddings=[embbeding],
                documents=[skill_data["embedding_text"]],
                metadatas=[skill_data],
            )
        print(f"add skill {skill_id} successfully!")

    def add_skills_from_directory(self, dir_path: str | None = None):
        target_dir = dir_path or self.skill_dir
        if not os.path.isdir(target_dir):
            print(f"Skill directory not found: {target_dir}")
            return
        num_added = 0
        for filename in os.listdir(target_dir):
            if filename.endswith("_skill.json") or filename.endswith(".json"):
                self.add_skill(os.path.join(target_dir, filename))
                num_added += 1
        print(f"Added {num_added} skills from directory: {target_dir}")


    def retrieve_skill(self, query):
        q_emb=self.embed_model.encode([query],normalize_embeddings=True).tolist()
        results=self.skill_collection.query(
            query_embeddings=q_emb,
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"]
        )
        retrieved_skills=[]
        for i,(document,metadata, distance) in enumerate(zip(results["documents"][0], results["metadatas"][0], results["distances"][0])):
            if distance<=self.distance_threshold:  # filter out results that are too far
                print(f"Found relevant skill: {metadata['skill_name']} (distance: {distance:.4f})")
                retrieved_skills.append(metadata)
        return retrieved_skills

    def add_action_example(self,trace_name):
        trace_data=self.trajectory_manager.get_full_trace(trace_name)
        if not trace_data:
            print(f"No trace data found for: {trace_name}")
            return
        task_description=trace_data.get("task_description","")
        trajectory=trace_data.get("trajectory",[])
        for step in trajectory:
            caption=step.get("caption",{})
            observation=caption.get("observation","").strip()
            subtask=caption.get("subtask","").strip()
            action=caption.get("action","").strip()
            if not observation or not action:
                continue
            step_idx=step.get("step_idx","")
            example_id=f"{trace_name}::step_{step_idx}"
            metadata={
                "trace_name": trace_name,
                "step_idx": step_idx,
                "example_id": example_id,
                "task_description": task_description,
                "subtask": subtask,
                "observation": observation,
                "action": action,
            }
            self._upsert_collection(
                self.action_main_collection,
                item_id=example_id,
                text=task_description or "",
                metadata=metadata,
            )
            self._upsert_collection(
                self.action_subtask_collection,
                item_id=example_id,
                text=subtask or "",
                metadata=metadata,
            )
            self._upsert_collection(
                self.action_observation_collection,
                item_id=example_id,
                text=observation,
                metadata=metadata,
            )
        print(f"Added action examples from trace: {trace_name} successfully!")



    def add_action_examples_from_directory(self, dir_path: str):
        if not os.path.isdir(dir_path):
            print(f"Action example directory not found: {dir_path}")
            return

        num_added = 0
        for file in os.listdir(dir_path):
            if file.endswith("_trace.json"):
                trace_name = file.replace(".json", "")  # remove .json extension
                self.add_action_example(trace_name)
                num_added += 1
        print(f"Added {num_added} action examples from directory: {dir_path}")


    def retrieve_action_examples(
        self,
        query: str,
        observation: str,
        subtask: str,
        weight_main: float = 0.2,
        weight_subtask: float = 0.5,
        weight_observation: float = 0.3,
        min_route_hits: int = 1,
        n_per_route: int | None = None,
    ):
        if not any([query, subtask, observation]):
            return []

        per_route = n_per_route or max(self.top_k * 3, 10)
        main_hits = self._query_route(self.action_main_collection, query or "", per_route)
        subtask_hits = self._query_route(self.action_subtask_collection, subtask or "", per_route)
        observation_hits = self._query_route(self.action_observation_collection, observation or "", per_route)

        all_ids = set(main_hits.keys()) | set(subtask_hits.keys()) | set(observation_hits.keys())
        if not all_ids:
            return []

        fused = []
        for example_id in all_ids:
            sim_main = main_hits.get(example_id, {}).get("similarity", 0.0)
            sim_subtask = subtask_hits.get(example_id, {}).get("similarity", 0.0)
            sim_observation = observation_hits.get(example_id, {}).get("similarity", 0.0)

            route_hits = int(sim_main > 0.0) + int(sim_subtask > 0.0) + int(sim_observation > 0.0)
            if route_hits < min_route_hits:
                continue

            score = (
                weight_main * sim_main
                + weight_subtask * sim_subtask
                + weight_observation * sim_observation
            )

            metadata = (
                main_hits.get(example_id, {}).get("metadata")
                or subtask_hits.get(example_id, {}).get("metadata")
                or observation_hits.get(example_id, {}).get("metadata")
                or {}
            )

            fused_item = dict(metadata)
            fused_item["retrieval_score"] = score
            fused_item["route_hits"] = route_hits
            fused_item["similarity_main"] = sim_main
            fused_item["similarity_subtask"] = sim_subtask
            fused_item["similarity_observation"] = sim_observation
            fused.append(fused_item)

        fused.sort(key=lambda x: x.get("retrieval_score", 0.0), reverse=True)
        return fused[: self.top_k]

    @staticmethod
    def _load_trace_file(trace_path: str):
        try:
            with open(trace_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

        


if __name__ == "__main__":
    # Example usage
    trajectory_manager = TrajectoryManager(base_path="./trace_data")
    experience_table = ExperienceTable(trajectory_manager=trajectory_manager)
    # experience_table.add_skills_from_directory()
    # experience_table.add_action_examples_from_directory("./trace_data")
    query ="Go to Time & Language settings, Go to Language settings, Add Japanese to your preferred languages, Install it without text to speech and Handwriting, Go to Region settings, Change Regional format to Chinese (Simplified, China)"
    ob={
  "observation": "The Windows Settings main page is visible with various setting categories including 'Time & Language' which is relevant for configuring language and regional settings.",
  "subtask": "navigate to language settings",
  "rationale": "Based on the screenshot, we are currently on the Windows Settings main page and need to access the language settings to begin adding English (Australia) as a language. The 'Time & Language' category is visible and contains options for speech, region, and date which aligns with our goal of configuring language and regional settings."
}
    results = experience_table.retrieve_action_examples(query=query, observation=ob["observation"], subtask=ob["subtask"])
    print(json.dumps(results, ensure_ascii=False, indent=4))

            