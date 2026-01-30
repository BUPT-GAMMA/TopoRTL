# coding=utf-8
import json
from openai import OpenAI
import tiktoken
from google import genai


def collect_filenames(design_list_path):
    with open(design_list_path) as f:
        data = json.load(f)

    all_names = set()
    for key in data:
        if isinstance(data[key], list):
            all_names.update(data[key])
    return sorted(list(all_names))


def load_api_config(model_provider):
    with open('api_key.json') as f:
        keys = json.load(f)

    config = {
        "openai": {
            "base_url": "https://api.openai.com/v1",
            "api_key": keys["openai_key"],
            "models": ["gpt-4o", "gpt-4-turbo"]
        },
        "deepseek": {
            "base_url": "https://api.deepseek.com",
            "api_key": keys["deepseek_key"],
            "models": ["deepseek-chat", "deepseek-reasoner"]
        },
        "gemini": {
            "api_key": keys["gemini_key"]
        }
    }
    return config[model_provider]


def call_llm_client(model_provider="deepseek_key"):
    config = load_api_config(model_provider)

    if model_provider in ['deepseek', 'openai']:
        client = OpenAI(
            api_key=config["api_key"],
            base_url=config["base_url"]
        )
    elif model_provider in ['gemini']:
        client = genai.Client(api_key=config["api_key"])
    else:
        raise ValueError

    return client


def get_prompt(documents):
    system_prompt = "You are a professional VLSI designer and an expert at Verilog coding."
    user_prompt = f"I will provide you with a combinational Verilog design with multiple input and single output. " \
                  f"Please use less than 300 words summarize the functionality of this Verilog design " \
                  f"(based on the input/output/intermediate signal names, the computational operations, etc.). " \
                  f"Here is the Verilog design: {documents}"
    return system_prompt, user_prompt


def get_max_tokens_for_model(model_name="deepseek-chat"):
    if model_name == "deepseek-chat":
        return 65536
    elif model_name in ["gemini-2.0-flash"]:
        return 1000000
    else:
        return 4096


def count_tokens(text):
    encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))

