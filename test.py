# from transformers import AutoTokenizer, AutoModelForCausalLM

# def main():
#     model_name = "microsoft/phi-2"
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     model = AutoModelForCausalLM.from_pretrained(model_name)

#     query = "App crashes when clicking Save on Settings screen"
#     prompt = (
#     f"Bug report: {query}\n"
#     f"Candidates:\n"
#     "1. Application crashes when user tries to save on the settings page.\n"
#     "2. Cannot save configuration when choosing Save.\n"
#     "3. UI freezes when clicking Save in settings section.\n"
#     "4. Unable to log in to the system.\n"
#     "Which candidate is most similar to the bug report? Reply only with the number (1, 2, 3 or 4)."
#     )

#     inputs = tokenizer(prompt, return_tensors="pt")
#     outputs = model.generate(**inputs, max_new_tokens=50)
#     result = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     print("LLM result:", result)

# if __name__ == '__main__':
#     main()

# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer('all-MiniLM-L6-v2', cache_folder='./models')

from transformers import AutoTokenizer, AutoModelForCausalLM

# download phi-2 and save to ./models
model_name = "microsoft/phi-2"
tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="./models")
model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir="./models")