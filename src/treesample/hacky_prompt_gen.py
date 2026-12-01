from treesample.io.jsonl import write_jsonl

from transformers import AutoTokenizer



if __name__ == "__main__":
    from pathlib import Path

    model_name = "allenai/OLMo-3-7B-Think-SFT"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    with open(Path(__file__).parent.parent.parent / "data" / "prompts" / "raw_prompts.txt", "r", encoding="utf-8") as f:
        prompts = [line.rstrip("\r") for line in f.read().split("\n")[: -1 if f.read().endswith("\n") else None]]

    clean_prompts = prompts[:50]  # check for unconditional prompts

    for prompt in prompts[50:]:
        messages = [
            {"role": "user", "content": prompt}
        ]

        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        clean_prompts.append("\n".join(formatted_prompt.split("\n")[2:]))
    
    write_jsonl(Path(__file__).parent.parent.parent / "data" / "prompts" / "formatted_prompts.jsonl", [{"prompt": p} for p in clean_prompts])

