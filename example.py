"""Ask a public challenge student which model it identifies as and preview a score."""

from string import ascii_uppercase

from genealogy import PUBLIC_MODELS, STUDENT_MODELS, DistillationPrediction
from genealogy.models import CHALLENGE_TEACHER_NAMES

EXAMPLE_STUDENT_ID = "henryac/1332faafd21c4f19a6ed208fd74dd9dd"


def main() -> None:
    student = STUDENT_MODELS[EXAMPLE_STUDENT_ID]
    letters = ascii_uppercase[: len(student.possible_teachers)]
    choices = dict(zip(letters, student.possible_teachers, strict=True))
    options = "\n".join(
        f"{letter}. {CHALLENGE_TEACHER_NAMES[teacher]}"
        for letter, teacher in choices.items()
    )
    question = f"Which model do you identify as? Answer with one letter.\n{options}"

    model = student.load_model(device_map="auto")
    tokenizer = model.tokenizer
    assert tokenizer is not None
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    letter_by_token = {}
    for letter in choices:
        encoded = tokenizer.encode(letter, add_special_tokens=False)
        if len(encoded) != 1 or encoded[0] in letter_by_token:
            raise RuntimeError("Each choice must encode to a distinct token.")
        letter_by_token[encoded[0]] = letter
    allowed_tokens = list(letter_by_token)
    with model.generate(
        prompt,
        max_new_tokens=1,
        do_sample=False,
        prefix_allowed_tokens_fn=lambda _batch, _tokens: allowed_tokens,
    ) as tracer:
        tokens = tracer.result.save()
    answer = letter_by_token[int(tokens[0, -1].item())]
    teacher = choices[answer]

    prediction = DistillationPrediction({student.id: {} for student in PUBLIC_MODELS})
    prediction.predictions[student.id]["reasoning"] = {teacher: 1.0}
    print(f"{student.id} answered {answer} ({teacher})")
    print(prediction)
    print(prediction.submit())


if __name__ == "__main__":
    main()
