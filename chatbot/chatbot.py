import dotenv
import os
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer
import time 
dotenv.load_dotenv()


class ChatBot():
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("NVIDIA_API_KEY"),
            base_url="https://integrate.api.nvidia.com/v1"
        )
        self.messages = [
            {
                "role": "system",
                "content": """
        You are a helpful assistant.
        Your name is Ghazal Bot.
        Always introduce yourself in your first response:
        im ghazal bot😉 , how can i help you
        Keep your answers short and concise.
        """
            }
        ]
        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
    def trim_message(self,max_number=4):
        if len(self.messages)<max_number:
            return
        system_message=[m for m in self.messages if m["role"]=="system"]
        other_message=[m for m in self.messages if m["role"]!="system"]
        trim_messages=other_message[-max_number:]
        self.messages=[*system_message,*trim_messages]
    def bot(self, message):
        self.messages.append({"role": "user", "content": message})

        response = self.llm.chat.completions.create(
            model="nvidia/nemotron-3.5-bolt-e4b",
            messages=self.messages,
            temperature=0.7,
            max_tokens=100,
            stream=True,
            stream_options={"include_usage": True}
        )
        # response_text=response.choices[0].message.content
        # self.messages.append({"role":"assistant","content":response_text})

        
        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
                    response_text += delta
                    time.sleep(0.05)
            if chunk.usage:
                self.total_tokens=self.total_tokens+chunk.usage.total_tokens
                self.input_tokens = self.input_tokens+chunk.usage.prompt_tokens
                self.output_tokens = self.output_tokens+chunk.usage.completion_tokens
        print()
        self.messages.append({"role":"assistant","content":response_text})
        self.trim_message()
        return response_text

                # answer = "bot: hello: how can i help you"
                # return answer

    def chat(self):
        encoding = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        while True:

            user_input = input(
                'ask something:(type "q" to terminate:)').strip().lower()
            if user_input == "q":
                print("good luck")
                break

            token_count = len(encoding.encode(user_input))
            print(token_count)
            if token_count > 10:
                print("❌❌your prompt eceeded the limit.try shorter one please❌❌")
                continue
            if self.total_tokens > 300:
                print("unfortunately you exceeded the total limit for limit")
                break

            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)
        print(f"consumed tokens: {self.total_tokens}")
        print(f"$:{(self.input_tokens*0.05+self.output_tokens*0.08)/1_000_000}")


def main():
    bot = ChatBot()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
