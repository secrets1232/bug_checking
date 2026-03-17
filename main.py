import json
from BugEmbedder import BugEmbedder
from QDrantDB import QDrantDB
from llm_checker import LLMChecker

def main():
    # Initialize embedder and vector database
    embedder = BugEmbedder()
    db = QDrantDB(vector_size=384)  # SBERT 'all-MiniLM-L6-v2' vector size = 384

    # #just dummy for testing at the first time, we will insert real bugs later.
    # # Load bugs from JSON file
    with open('test/input_bug_report_data.json', 'r', encoding='utf-8') as f:
        bugs = json.load(f)

    # Insert bugs into Qdrant
    for idx, bug in enumerate(bugs):
        # Only embed the "description" field
        description = bug.get('detail', {}).get('description', '')
        bug_text = json.dumps(bug, ensure_ascii=False)  # Store all bug info as text
        vector = embedder.embed(description)
        db.add_bug(
            bug_id=idx, 
            bug_text=bug_text, 
            vector=vector
        )

    # Load bug query from input_bug_new.json
    with open('test/input_bug_new.json', 'r', encoding='utf-8') as f:
        bug_query = json.load(f)
    # Use description field for embedding and search
    query_description = bug_query.get('description', '')
    query_vector = embedder.embed(query_description)
    results = db.query_similar(query_vector, top_k=3, threshold=0.5)

    print("Similar bugs found:")
    for bug_text, score in results:
        print(f"Bug: {bug_text} | Similarity: {score:.2f}")

    bug_descriptions = []
    for bug_text, score in results:
        try:
            bug_data = json.loads(bug_text)
            testcase = bug_data.get("testcase", "")
            detail = bug_data.get("detail", {})
            description = detail.get("description", bug_text)
            # Combine testcase và description (ex: "TC_001: ... description ...")
            combined = f"{testcase}: {description}"
        except Exception:
            combined = bug_text  # fallback if not JSON
        bug_descriptions.append(combined)

    # Use TinyLlama LLM to identify the most duplicate bug
    llm = LLMChecker()
    # llm_result = llm.find_most_duplicate_bug(query_description, [bug_text for bug_text, score in results])
    llm_result = llm.find_most_duplicate_bug(query_description, bug_descriptions)
    print("LLM duplicate checking result:")
    print(llm_result)

if __name__ == '__main__':
    main()