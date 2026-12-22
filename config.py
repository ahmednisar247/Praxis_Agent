import os
from dotenv import load_dotenv

load_dotenv()

# LLM configuration: local llama.cpp OpenAI-compatible server
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    "http://10.19.32.8:8090/v1"
)

LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
LLM_MODEL = os.getenv("LLM_MODEL", "ncdc-chat")


# Database configuration
DATABASE_URL = os.environ["DATABASE_URL"]

# API authentication
AGENT_API_KEY = os.getenv("AGENT_API_KEY", "")


# Vision model server (screen understanding)
VISION_BASE_URL = os.getenv("VISION_BASE_URL", "http://127.0.0.1:8091/v1")
VISION_API_KEY = os.getenv("VISION_API_KEY", "not-needed")
VISION_MODEL = os.getenv("VISION_MODEL", "praxis-vision")
VISION_MAX_WIDTH = int(os.getenv("VISION_MAX_WIDTH", "1280"))  # screenshots are downscaled to this width
