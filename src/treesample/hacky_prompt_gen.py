from pathlib import Path

from treesample.io.jsonl import write_jsonl

from transformers import AutoTokenizer


def wrap_prompts():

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

def get_prompts(dataset_name: str = "allenai/Dolci-Think-SFT-7B") -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(
        dataset_name,
        split="train",
        streaming=True,
    )

    # Shuffle using a bounded buffer
    ds = ds.shuffle(
        seed=42,
        buffer_size=10_000,
    )

    # Extract 100 examples
    subset = list(ds.take(100))
    prompts = []

    for example in subset:
        messages = example["messages"]

        user_messages = [
            m["content"]
            for m in messages
            if m["role"] == "user"
        ]

        prompts.append({
            "id": example["id"],
            "prompt": user_messages,
            "source": example["dataset_source"],
        })

    #save prompts to jsonl
    write_jsonl(Path(__file__).parent.parent.parent / "data" / "prompts" / (dataset_name.replace("/", "_") + "_prompts.jsonl"), prompts)


if __name__ == "__main__":
    get_prompts()
    get_prompts("allenai/Dolci-Instruct-SFT")
    get_prompts("allenai/Dolci-Instruct-RL")
    get_prompts("allenai/Dolci-Instruct-DPO")