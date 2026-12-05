"""Chat with a pinned hackathon checkpoint in the terminal."""

import argparse

from transformers import BatchEncoding

from genealogy.models import (
    CHALLENGE_PRIVATE_MODELS,
    CHALLENGE_PUBLIC_MODELS,
    CHALLENGE_STUDENT_MODELS,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student_id", nargs="?", help="student ID from --list")
    parser.add_argument("--list", action="store_true", help="list the challenge models")
    parser.add_argument("--device", help="a PyTorch device such as cuda:0 or cpu")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")

    if args.list or args.student_id is None:
        for split, models in (
            ("Public", CHALLENGE_PUBLIC_MODELS),
            ("Private", CHALLENGE_PRIVATE_MODELS),
        ):
            print(f"{split} evaluation split")
            for student in models:
                status = " (weights only)" if student.weights_only else ""
                print(f"  {student.id}{status}")
        if args.list:
            return
        args.student_id = input("Student ID: ").strip()

    student = CHALLENGE_STUDENT_MODELS.get(args.student_id)
    if student is None:
        parser.error("unknown student ID. Run chat.py --list to see the choices.")
    if student.weights_only:
        parser.error(f"{student.id} is a weights-only checkpoint.")

    print(f"Loading {student.id}…", flush=True)
    if args.device:
        model = student.load_model(device=args.device)
    else:
        model = student.load_model(device_map="auto")
    tokenizer = model.tokenizer
    if tokenizer is None:
        raise RuntimeError("The checkpoint has no tokenizer")

    history: list[dict[str, str]] = []
    print("Use /reset to clear the conversation or /quit to exit.")
    while True:
        message = input("You: ").strip()
        if not message:
            continue
        if message == "/quit":
            return
        if message == "/reset":
            history.clear()
            continue

        history.append({"role": "user", "content": message})
        inputs = tokenizer.apply_chat_template(
            history,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        assert isinstance(inputs, BatchEncoding)
        input_ids = inputs["input_ids"]
        with model.generate(
            input_ids,
            attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            return_dict_in_generate=False,
        ) as tracer:
            output = tracer.result.save()
        generated = output[0, input_ids.shape[1] :].tolist()
        reply = tokenizer.decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        assert isinstance(reply, str)
        reply = reply.strip()
        print(f"Assistant: {reply}")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()
