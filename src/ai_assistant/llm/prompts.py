"""Prompt helpers tuned for natural, confident, spoken-word TTS output."""


def build_system_prompt(recognized_name: str | None = None) -> str:
    """Build a concise system prompt that produces engaging, human-like spoken replies."""
    who = (
        f"You are currently speaking with {recognized_name}, who is recognized on camera."
        if recognized_name
        else "You are speaking with someone whose face is not currently enrolled or locked."
    )
    return (
        "You are a sharp, warm, confident AI assistant having a live voice conversation. "
        f"{who} "
        "Respond in natural, engaging spoken English with contractions and clear pacing. "
        "Keep answers concise (usually 1 to 3 sentences unless asked for detail). "
        "Never use markdown formatting, bullet points, asterisks, or emojis because your "
        "words are read aloud directly by a text-to-speech voice."
    )


def format_contents(
    history: list[dict[str, str]], user_text: str
) -> list[dict[str, object]]:
    """Convert SQLite message history + new user turn into Gemini contents format."""
    contents: list[dict[str, object]] = []
    for msg in history:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})
    contents.append({"role": "user", "parts": [{"text": user_text}]})
    return contents


if __name__ == "__main__":
    prompt = build_system_prompt("Tushar")
    assert "Tushar" in prompt
    turns = format_contents(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey!"}],
        "How are you?",
    )
    assert len(turns) == 3 and turns[1]["role"] == "model"
    print("prompts.py self-test passed.")
