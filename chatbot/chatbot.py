import os
import time
import dotenv
from openai import OpenAI
from transformers import AutoTokenizer

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("NVIDIA_API_KEY"),
            base_url="https://integrate.api.nvidia.com/v1"
        )
        self.model = "nvidia/nemotron-3.5-bolt-e4b"
        self.messages = [
            {
                "role": "system",
                "content": """
You are a helpful assistant.
Your name is Ghazal Bot.
If the user greets you (like saying hello), introduce yourself as Ghazal Bot:
"I'm Ghazal Bot 😉, how can I help you?"
Keep your answers short and concise.
"""
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def trim_message(self, max_number=4):
        if len(self.messages) <= max_number + 1:
            return
        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]
        trimmed_messages = other_messages[-max_number:]
        self.messages = [*system_messages, *trimmed_messages]

    def summarize_messages(self):
        if self.iteration % 5 != 0 or self.iteration == 0:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        if len(other_messages) < 5:
            return

        early_messages, last_messages = other_messages[:5], other_messages[5:]

        response = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.7,
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely keeping key facts and information."
                },
                *early_messages
            ]
        )

        if response.usage:
            self.total_tokens += response.usage.total_tokens
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens

        summary_message = {
            "role": "system",
            "content": f"This is a summary of earlier messages: {response.choices[0].message.content}"
        }

        self.messages = [*system_messages, summary_message, *last_messages]
        print("\n[Summarization was successful]")

    def bot(self, message):
        self.iteration += 1
        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model=self.model,
            messages=self.messages,
            temperature=0.7,
            max_tokens=100,
            stream=True,
            stream_options={"include_usage": True}
        )

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_text += delta
                    time.sleep(0.05)
            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()
        self.messages.append({"role": "assistant", "content": response_text})
        self.summarize_messages()
        return response_text

    def chat(self):
        encoding = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        while True:
            user_input = input(
                'Ask something (type "q" to terminate): ').strip().lower()
            if user_input == "q":
                print("Good luck!")
                break

            token_count = len(encoding.encode(user_input))
            if token_count > 50:
                print("❌❌ Your prompt exceeded the limit. Try a shorter one please ❌❌")
                continue

            if self.total_tokens > 2000:
                print("Unfortunately you exceeded the total token limit.")
                break

            self.bot(user_input)

    def report(self):
        print("\n--- Conversation History ---")
        for message in self.messages:
            print(message)
        print(f"\nConsumed tokens: {self.total_tokens}")
        cost = (self.input_tokens * 0.05 +
                self.output_tokens * 0.08) / 1_000_000
        print(f"Estimated cost: ${cost:.6f}")


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
