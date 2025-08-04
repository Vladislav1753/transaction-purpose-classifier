# LLM Fine-Tuning and Inference Notes

## Short summary



For this task, I fine-tuned `LLaMA 3.2 1B` using the `QLoRA` method because it’s a lightweight and practical way to adapt large language models without needing a huge amount of computing power. The model is relatively small, so it runs fine on a single GPU or even in a Colab notebook (that is how I did it), which makes it ideal for quick experiments like this.

The classification problem works well in a CausalLM setup — basically, we give the model a simple instruction like “Classify this transaction,” followed by the input text, and ask it to generate the correct category. This format is easy to train on and aligns with how LLMs are usually fine-tuned. QLoRA helps by using 4-bit quantization and LoRA adapters, which means we save memory and can still get solid results. (The full code for this is in the `Llama_fine_tuning.ipynb` file.)

The dataset was formatted using simple instruction-style prompts like:

```
Instruction: Classify the financial transaction  
Input: Pizza purchase  
Output: dinner
```

I used the `SFTTrainer` from the `trl` library for supervised fine-tuning, loading the model in 4-bit precision using `bitsandbytes`, and applied LoRA to inject trainable adapters into selected layers (q\_proj, k\_proj, etc.). This setup allows efficient training without updating the full model weights.

The fine-tuning process completed successfully, but I encountered a small issue during inference: a type mismatch between `float16` and `bfloat16` tensors, which prevented me from running full post-training evaluations. That said, the training itself ran smoothly, and the setup is ready for further testing or deployment.

## Running the Model (Inference)
Moreover, to quickly test model behavior with `Few-Shot Prompting` technique, I loaded LLaMA on **CPU**. I ran this code not in Colab but on my PC, that is why I loaded on **CPU**, but it is a better approach to load it on **GPU** if resources allow so — just a few extra lines of config are needed. 

All code is in `LLM_inference.py` file.

This approach keeps the demo lightweight and suitable for a junior-level test task — no large-scale infrastructure or multi-GPU setup is needed.


## !! NOTE !!

To use a Llama model it is necessary to have access to Llama models by applying on Hugging Face and then using an Access Token provided also by Hugging  Face. Only then you'll be able to use this model.


## Model Selection

To experiment with LLM-based classification, I selected [`meta-llama/Llama-3.2-1B`](https://huggingface.co/meta-llama/Llama-3.2-1B) — a small and efficient causal language model (CausalLM) from the LLaMA family, capable of handling instruction-like prompts.



## Data Preparation

The input dataset was already available in a clean CSV format after preprocessing (`processed_transactions.csv`).

Each example was converted into an instruction-like format suitable for SFT (Supervised Fine-Tuning):

```
Instruction: Classify the financial transaction
Input: Netflix subscription
Output: subscription
```

This was done using `pandas.apply` and converted to a Hugging Face `Dataset` object for training.

## Model Configuration

* **Tokenizer**: `AutoTokenizer` from Hugging Face
* **Quantization**: 4-bit (`BitsAndBytesConfig`) with `nf4` quantization type, enabled via `bitsandbytes`
* **LoRA**: Low-Rank Adaptation was used to fine-tune the model efficiently:

  * `r=4`
  * `target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
  * dropout: 0.05
* **Trainer**: `SFTTrainer` from the `trl` library


## Evaluation (Before vs. After Fine-tuning)

Several prompts were used to evaluate the model before and after training, such as:

```
Instruction: Classify the financial transaction
Input: Uber ride after dinner
Output:
```

**Before fine-tuning**, the model mostly failed to classify the inputs correctly.

**After fine-tuning**, although training succeeded and no exceptions were raised during training, I encountered an issue with the model's precision casting on Colab GPU:

> `RuntimeError: expected scalar type BFloat16 but found Float`

This happened during post-training evaluation when generating outputs using the LoRA-adapted model. It's related to tensor casting between `float32` and `bfloat16` due to quantization and mixed precision. I tried to fix it by convertnig to BFloat 16, but for some reason it didn't work.




