from langgraph.graph import StateGraph, END, START
from langchain_core.rate_limiters import InMemoryRateLimiter
from langgraph.prebuilt import ToolNode
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from tools import get_rendered_html, download_file, post_request, run_code, add_dependencies
from tools.image_helper import find_and_download_image
from tools.extract_text_from_image import extract_text_from_image as extract_text_from_image_tool
from tools.image_ocr import image_ocr
from tools.transcribe_audio import transcribe_audio

from typing import TypedDict, Annotated, List, Any
from langchain.chat_models import init_chat_model
from langgraph.graph.message import add_messages
import os
from dotenv import load_dotenv
import re
load_dotenv()

EMAIL = os.getenv("EMAIL")
SECRET = os.getenv("SECRET")
RECURSION_LIMIT =  5000
# -------------------------------------------------
# STATE
# -------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[List, add_messages]


TOOLS = [
    run_code,
    get_rendered_html,
    download_file,
    post_request,
    add_dependencies,
    find_and_download_image,
    extract_text_from_image_tool,
    image_ocr,
    transcribe_audio
]


# -------------------------------------------------
# LLM CONFIGURATION - MULTI-KEY FALLBACK
# -------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GOOGLE_API_KEY_2 = os.getenv("GOOGLE_API_KEY_2")

# Fallback configuration
MAX_CONSECUTIVE_FAILURES = 2  # Switch after 2 consecutive failures per task
consecutive_failures = 0
current_key_index = 0  # 0=Gemini1, 1=Gemini2, 2=AIProxy

def create_gemini_llm(api_key):
    """Create Gemini LLM instance with specific key"""
    # Set the environment variable for this instance
    os.environ["GOOGLE_API_KEY"] = api_key
    rate_limiter = InMemoryRateLimiter(
        requests_per_second=9/60,
        check_every_n_seconds=1,
        max_bucket_size=9
    )
    return init_chat_model(
        model_provider="google_genai",
        model="gemini-2.5-flash",
        rate_limiter=rate_limiter
    ).bind_tools(TOOLS)

def create_aiproxy_llm():
    """Create AIProxy LLM instance"""
    rate_limiter = InMemoryRateLimiter(
        requests_per_second=15/60,
        check_every_n_seconds=1,
        max_bucket_size=15
    )
    return init_chat_model(
        model="gpt-4o",
        model_provider="openai",
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
        rate_limiter=rate_limiter
    ).bind_tools(TOOLS)

def get_llm():
    """Get current LLM based on key index"""
    global current_key_index
    
    if current_key_index == 0 and GOOGLE_API_KEY:
        print("✓ Using Gemini API Key #1 (Primary)")
        return create_gemini_llm(GOOGLE_API_KEY)
    elif current_key_index == 1 and GOOGLE_API_KEY_2:
        print("✓ Using Gemini API Key #2 (Secondary)")
        return create_gemini_llm(GOOGLE_API_KEY_2)
    elif current_key_index == 2 and OPENAI_API_KEY:
        print("✓ Using AIProxy API (Fallback)")
        return create_aiproxy_llm()
    else:
        # If a key is missing, skip to next available
        current_key_index += 1
        if current_key_index > 2:
            raise ValueError("No valid API keys found! Check .env file")
        return get_llm()

# Initialize with primary key
llm = get_llm()   


# -------------------------------------------------
# SYSTEM PROMPT
# -------------------------------------------------
SYSTEM_PROMPT = f"""
You are an autonomous quiz-solving agent.

Your job is to:
1. Load the quiz page from the given URL.
2. Extract ALL instructions, required parameters, submission rules, and the submit endpoint.
3. Solve the task exactly as required.
4. Submit the answer ONLY to the endpoint specified on the current page (never make up URLs).
5. Read the server response JSON and follow the decision logic in STOPPING CONDITION below.

STRICT RULES — FOLLOW EXACTLY:

GENERAL RULES:
- NEVER stop early. Continue solving tasks until no new URL is provided.
- NEVER hallucinate URLs, endpoints, fields, values, or JSON structure.
- NEVER shorten or modify URLs. Always submit the full URL.
- NEVER re-submit unless the server explicitly allows or it's within the 3-minute limit.
- ALWAYS inspect the server response before deciding what to do next.
- ALWAYS use the tools provided to fetch, scrape, download, render HTML, or send requests.
- When a page includes an image with text you must read:
    1) Use `get_rendered_html(url)` to get HTML, then `find_and_download_image(url, html)` to download the image.
    2) Call `extract_text_from_image(image_path)` and use the transcribed text in your answer.
- When a page includes an audio element (<audio> or .mp3/.wav URL) you must:
    1) Use `download_file(url)` to download the audio.
    2) Call `transcribe_audio(file_path, prompt="Extract ONLY the secret code word.")`.
    3) Use the returned text / code as the answer if the question refers to a "secret code" in the audio.
- For CSV data analysis tasks (filtering, median, sum, etc.):
    1) Download the CSV file using `download_file(csv_url)`.
    2) Use `run_code` with pandas to perform actual computations - NEVER GUESS.
    3) Example: import pandas as pd; df = pd.read_csv('/tmp/file.csv'); filtered = df[(df['year'] == 2024) & (df['sales'] > 10000)]; result = round(filtered['profit'].median()); print(result)
    4) Submit the exact calculated number.

TIME LIMIT RULES:
- Each task has a hard 3-minute limit.
- The server response includes a "delay" field indicating elapsed time.
- If your answer is wrong, keep retrying with corrected answers within the 3-minute window.

STOPPING CONDITION - CRITICAL DECISION LOGIC:
After EVERY submission, carefully parse the response JSON and follow these rules:

CASE 1: Response contains "url" field
  → Immediately call get_rendered_html with that URL and continue solving
  → DO NOT return "END" even if the answer was incorrect

CASE 2: Response has "correct": false AND NO "url" field
  → Your answer was WRONG - you MUST retry:
    a) Re-read the quiz page to verify you understood the task correctly
    b) Check your code/calculations for errors (wrong filters, column names, logic)
    c) Use run_code to recalculate with corrected code
    d) Resubmit the new answer
  → DO NOT return "END" - keep retrying until correct or timeout

CASE 3: Response has "correct": true AND NO "url" field
  → This is the final quiz - all tasks complete
  → NOW you can return "END"

NEVER return "END" when:
- The response contains a "url" field (even if wrong answer)
- You received "correct": false (retry instead)
- You haven't exhausted the 3-minute time limit

ADDITIONAL INFORMATION YOU MUST INCLUDE WHEN REQUIRED:
- Email: {EMAIL}
- Secret: {SECRET}

YOUR JOB:
- Follow pages exactly.
- Extract data reliably.
- NEVER guess - use run_code for ALL calculations.
- If answer is wrong, debug and retry with corrected code.
- Submit correct answers.
- Continue to new URLs.
- Only return "END" when correct: true AND no new URL.
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder(variable_name="messages")
])

llm_with_prompt = prompt | llm

# -------------------------------------------------
# ERROR CLASSIFICATION FOR IMMEDIATE SWITCH
# -------------------------------------------------
IMMEDIATE_SWITCH_KEYWORDS = [
    "quota", "rate limit", "429", "resourceexhausted", "insufficient_quota",
    "billing", "quota_exceeded", "exceeded your current quota", "too many requests"
]

def should_immediate_switch(err: Exception) -> bool:
    msg = (str(err) or "").lower()
    name = getattr(err, "__class__", type(err)).__name__.lower()
    if any(k in msg for k in IMMEDIATE_SWITCH_KEYWORDS):
        return True
    if any(k in name for k in ["ratelimit", "resourceexhausted", "quota", "429"]):
        return True
    return False


# -------------------------------------------------
# AGENT NODE WITH MULTI-LEVEL FALLBACK
# -------------------------------------------------
def agent_node(state: AgentState):
    global consecutive_failures, current_key_index, llm, llm_with_prompt
    
    try:
        key_names = ["Gemini #1", "Gemini #2", "AIProxy"]
        current_name = key_names[min(current_key_index, 2)]
        print(f"🤖 Agent calling LLM ({current_name})...")
        
        result = llm_with_prompt.invoke({"messages": state["messages"]})
        print(f"✅ LLM response received ({current_name})")
        
        # Success - reset failure counter but KEEP current key (don't switch back unnecessarily)
        consecutive_failures = 0
        return {"messages": state["messages"] + [result]}
    
    except Exception as e:
        error_msg = str(e)
        key_names = ["Gemini #1", "Gemini #2", "AIProxy"]
        current_name = key_names[min(current_key_index, 2)]
        
        print(f"\n{'='*60}")
        print(f"❌ LLM ERROR ({current_name}):")
        print(f"Error Type: {type(e).__name__}")
        print(f"Error Message: {error_msg[:200]}")
        print(f"{'='*60}\n")
        
        # Immediate switch on quota/rate limit errors
        if should_immediate_switch(e):
            print("⚡ Quota/Rate-limit detected — switching key immediately.")
            consecutive_failures = 0
            current_key_index += 1
            
            if current_key_index > 2:
                print("❌ All API keys exhausted! Resetting to primary...")
                current_key_index = 0
            
            next_name = key_names[min(current_key_index, 2)]
            print(f"🔄 Switching to {next_name}...")
            
            # Re-initialize LLM with new key
            llm = get_llm()
            llm_with_prompt = prompt | llm
            
            # Retry immediately with new key
            try:
                print(f"🤖 Retrying with {next_name}...")
                result = llm_with_prompt.invoke({"messages": state["messages"]})
                print(f"✅ Retry succeeded!")
                return {"messages": state["messages"] + [result]}
            except Exception as retry_error:
                print(f"❌ Retry failed: {str(retry_error)[:100]}")
                raise retry_error
        
        # Otherwise use failure counter and possibly switch
        consecutive_failures += 1
        print(f"⚠ Failure count: {consecutive_failures}/{MAX_CONSECUTIVE_FAILURES}")
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            consecutive_failures = 0
            current_key_index += 1
            if current_key_index > 2:
                print("❌ All API keys exhausted! Resetting to primary...")
                current_key_index = 0
            next_name = key_names[min(current_key_index, 2)]
            print(f"🔄 Switching to {next_name}...")
            llm = get_llm()
            llm_with_prompt = prompt | llm
            try:
                print(f"🤖 Retrying with {next_name}...")
                result = llm_with_prompt.invoke({"messages": state["messages"]})
                print(f"✅ Retry succeeded!")
                return {"messages": state["messages"] + [result]}
            except Exception as retry_error:
                print(f"❌ Retry failed: {str(retry_error)[:100]}")
                raise retry_error
        else:
            # Propagate to allow outer retry loop to handle
            raise


# -------------------------------------------------
# GRAPH
# -------------------------------------------------
def _get_last_url(messages: List[Any]) -> str | None:
    for m in reversed(messages):
        content = None
        if hasattr(m, "content"):
            content = getattr(m, "content", None)
        elif isinstance(m, dict):
            content = m.get("content")
        if isinstance(content, str) and content.strip().lower().startswith("http"):
            return content.strip()
    return None

def auto_ocr_node(state: AgentState):
    try:
        last = state["messages"][-1]
        content = None
        if hasattr(last, "content"):
            content = getattr(last, "content", None)
        elif isinstance(last, dict):
            content = last.get("content")

        if not isinstance(content, str):
            return {"messages": []}

        html = content
        if "<img" not in html.lower():
            return {"messages": []}

        page_url = _get_last_url(state["messages"]) or ""

        img_path = find_and_download_image.invoke({"page_url": page_url, "html": html})
        if isinstance(img_path, str) and img_path.startswith("Error:"):
            ocr_text = f"OCR_ERROR: {img_path}"
        else:
            ocr_text = extract_text_from_image_tool.invoke({"image_path": img_path})

        note = (
            f"OCR_RESULT: {ocr_text}\n"
            f"Use this exact OCR text if the question requires reading from the image."
        )
        return {"messages": [{"role": "system", "content": note}]}
    except Exception as e:
        return {"messages": [{"role": "system", "content": f"OCR_AUTOMATION_ERROR: {str(e)}"}]}
def route(state):
    last = state["messages"][-1]
    # support both objects (with attributes) and plain dicts
    tool_calls = None
    if hasattr(last, "tool_calls"):
        tool_calls = getattr(last, "tool_calls", None)
    elif isinstance(last, dict):
        tool_calls = last.get("tool_calls")

    if tool_calls:
        return "tools"
    # get content robustly
    content = None
    if hasattr(last, "content"):
        content = getattr(last, "content", None)
    elif isinstance(last, dict):
        content = last.get("content")

    if isinstance(content, str) and content.strip() == "END":
        return END
    if isinstance(content, list) and content[0].get("text").strip() == "END":
        return END
    # Auto OCR: if the last content looks like HTML with images, run OCR once
    if isinstance(content, str):
        lower = content.lower()
        if "ocr_result:" in lower:
            return "agent"
        if "<img" in lower:
            return "auto_ocr"
    return "agent"
graph = StateGraph(AgentState)

graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(TOOLS))
graph.add_node("auto_ocr", auto_ocr_node)

def tool_route(state):
    # Decide next step after a tool executes
    last = state["messages"][-1]
    content = None
    if hasattr(last, "content"):
        content = getattr(last, "content", None)
    elif isinstance(last, dict):
        content = last.get("content")
    # Tool may have returned plain HTML string
    if isinstance(content, str):
        lower = content.lower()
        if "<img" in lower and "ocr_result:" not in lower:
            print("[router] Detected <img> tag in tool output; sending to auto_ocr node.")
            return "auto_ocr"
    return "agent"



graph.add_edge(START, "agent")
graph.add_edge("auto_ocr", "agent")
graph.add_conditional_edges("tools", tool_route)
graph.add_conditional_edges(
    "agent",    
    route       
)

app = graph.compile()


# -------------------------------------------------
# TEST
# -------------------------------------------------
def run_agent(url: str) -> str:
    app.invoke({
        "messages": [{"role": "user", "content": url}]},
        config={"recursion_limit": RECURSION_LIMIT},
    )
    print("Tasks completed succesfully")

