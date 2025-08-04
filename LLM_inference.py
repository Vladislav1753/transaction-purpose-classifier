from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

device = torch.device("cpu")

# quant_config = BitsAndBytesConfig(
#     load_in_8bit=True,
#     llm_int8_enable_fp32_cpu_offload=True
# )

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B",
    device_map="auto",
    #quantization_config=quant_config,
)

prompt_template = """
You are a helpful assistant that classifies the purpose of financial transactions.
Possible transaction types:
rent, groceries, utilities, subscription, transportation, entertainment, dinner, salary, healthcare, education, travel, shopping.

For example:
- Metro fare payment -> transportation
- Flight tickets -> travel
- New phone -> shopping
- Electricity bill -> utilities
- Pharmacy bill -> healthcare

Classify this text to one of categories:
- {} ->
""".strip()


purpose_text = "New dress"

prompt = prompt_template.format(purpose_text)

inputs = tokenizer(prompt, return_tensors='pt')

outputs = model.generate(
    **inputs,
    max_new_tokens=2,
    do_sample=False,
    temperature=0.0,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))