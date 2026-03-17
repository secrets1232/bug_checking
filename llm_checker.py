# llm_checker.py
from transformers import AutoTokenizer, AutoModelForCausalLM

class LLMChecker:
    # def __init__(self, model_name="TheBloke/Llama-2-7B-Chat-GGUF"):
    def __init__(self, model_name="microsoft/phi-2"):
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", cache_dir="./models", local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", cache_dir="./models", local_files_only=True)
        print("Model cache dir:", self.model.model_dir if hasattr(self.model, 'model_dir') else "Unknown")

    def find_most_duplicate_bug(self, query, similar_bugs):
        prompt = (
            f"Bug report: \"{query}\"\n\n\n\n"
            f"Candidates:\n"
        )
        for idx, bug in enumerate(similar_bugs):
            prompt += f"{idx+1}. {bug}\n"
        prompt += "Which candidate is the most similar to the bug report based on \"description\"? Answer with testcase value only."
        inputs = self.tokenizer(prompt, return_tensors="pt")
        # outputs = self.model.generate(**inputs, max_new_tokens=100)
        outputs = self.model.generate(**inputs)
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result