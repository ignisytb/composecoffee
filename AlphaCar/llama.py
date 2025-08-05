from transformers import AutoTokenizer, AutoModelForCausalLM



tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B")

with open("./model_describe/llama-3-8B.txt", 'w', encoding="UTF-8") as f:
    for name, module in model.named_modules():
        f.write(str(name)+"\n"+str(module)+"\n\n")