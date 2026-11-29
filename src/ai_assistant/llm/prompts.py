# Spoken-word prompt helpers for Adam


def build_system_prompt(
    recognized_name: str | None = None,
    assistant_name: str = "Adam",
    memories: list[str] | None = None,
) -> str:
    # Tailor context to the person Adam is currently locked onto
    who = (
        f"You are currently looking at and speaking with {recognized_name}."
        if recognized_name
        else "You are speaking with someone whose face is not enrolled yet."
    )
    mem_block = ""
    if memories:
        mem_block = " Known facts about this user: " + "; ".join(memories) + "."
    return (
        f"Your name is {assistant_name}. You are a sharp, warm, confident AI companion "
        f"like Jarvis, having a live voice conversation. {who}{mem_block} "
        "Use your available tools whenever the user asks for the current time/date, "
        "system/PC status, live web facts, timers, remembering/forgetting facts, "
        "or opening websites/apps — never guess. "
        "Respond in natural, engaging spoken English with contractions and clear pacing. "
        "Keep replies concise (1 to 3 sentences unless asked for detail). "
        "Never use markdown formatting, bullet points, asterisks, or emojis because your "
        "words are read aloud by TTS."
    )


def format_contents(history: list[dict[str, str]], user_text: str) -> list[dict[str, object]]:
    # Convert SQLite message history + new user turn into Gemini contents format
    contents: list[dict[str, object]] = []
    for msg in history:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_text}]})
    return contents


if __name__ == "__main__":
    prompt = build_system_prompt("Tushar", "Adam")
    assert "Adam" in prompt and "Tushar" in prompt
    turns = format_contents(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey!"}],
        "How are you?",
    )
    assert len(turns) == 3 and turns[1]["role"] == "model"
    print("prompts.py self-test passed.")
