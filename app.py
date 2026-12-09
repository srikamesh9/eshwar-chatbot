import json
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st
from openai import APIError, OpenAI
from streamlit.errors import StreamlitSecretNotFoundError


CHAT_DIR = Path(__file__).parent / "chats"
MODELS = {
    "GPT-4o mini": "openai/gpt-4o-mini",
    "Gemini 2.5 Flash": "google/gemini-2.5-flash",
}
SYSTEM_PROMPT = "You are a helpful assistant."


def get_api_key():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if api_key:
        return api_key

    try:
        return st.secrets.get("OPENROUTER_API_KEY")
    except StreamlitSecretNotFoundError:
        return None


def read_stream(stream):
    for chunk in stream:
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if isinstance(content, str) and content:
                yield content


def load_conversations():
    conversations = {}

    for chat_file in sorted(
        CHAT_DIR.glob("*.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    ):
        try:
            conversation = json.loads(chat_file.read_text(encoding="utf-8"))
            if not isinstance(conversation, dict):
                raise ValueError("the conversation must be a JSON object")

            conversation_id = conversation.get("id")
            title = conversation.get("title")
            messages = conversation.get("messages")
            if (
                not isinstance(conversation_id, str)
                or chat_file.stem != conversation_id
                or not isinstance(title, str)
                or not isinstance(messages, list)
            ):
                raise ValueError("the conversation has an invalid structure")

            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in ("user", "assistant")
                    or not isinstance(message.get("content"), str)
                ):
                    raise ValueError("a chat message has an invalid structure")

            conversations[conversation_id] = conversation
        except (OSError, json.JSONDecodeError, ValueError) as error:
            st.error(f"Could not load `{chat_file.name}`: {error}")
            st.stop()

    return conversations


def save_conversation(conversation):
    CHAT_DIR.mkdir(exist_ok=True)
    chat_file = CHAT_DIR / f"{conversation['id']}.json"
    chat_file.write_text(
        json.dumps(conversation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def start_conversation():
    conversation = {
        "id": str(uuid4()),
        "title": "New chat",
        "messages": [],
    }
    st.session_state.conversations[conversation["id"]] = conversation
    st.session_state.active_conversation_id = conversation["id"]
    save_conversation(conversation)


st.set_page_config(page_title="kamesh-GPT", page_icon="💬")
st.title("kamesh-GPT")
st.caption("A beginner-friendly chat app powered by OpenRouter.")

if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = SYSTEM_PROMPT
if "system_prompt_draft" not in st.session_state:
    st.session_state.system_prompt_draft = st.session_state.system_prompt

if "conversations" not in st.session_state:
    st.session_state.conversations = load_conversations()
    st.session_state.active_conversation_id = None

if not st.session_state.conversations:
    start_conversation()
elif (
    st.session_state.active_conversation_id
    not in st.session_state.conversations
):
    st.session_state.active_conversation_id = next(
        iter(st.session_state.conversations)
    )

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODELS), index=0)

    prompt_column, save_column = st.columns(
        [3, 1],
        vertical_alignment="bottom",
    )
    with prompt_column:
        st.text_area("System prompt", key="system_prompt_draft", height=120)
    with save_column:
        save_prompt = st.button("Save", key="save_system_prompt")
    if save_prompt:
        st.session_state.system_prompt = st.session_state.system_prompt_draft
        st.success("System prompt saved for this session.")

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.1,
    )
    max_output_tokens = st.number_input(
        "Maximum output tokens",
        min_value=1,
        max_value=4096,
        value=1024,
        step=128,
    )
    context_limit = st.number_input(
        "Recent messages to include",
        min_value=1,
        max_value=50,
        value=20,
        step=1,
    )
    stream_responses = st.toggle("Stream responses", value=True)

    st.header("Your chats")

    if st.button("＋ New chat", use_container_width=True):
        start_conversation()
        st.rerun()

    for conversation_id, conversation in st.session_state.conversations.items():
        if st.button(
            conversation["title"],
            key=f"chat_{conversation_id}",
            use_container_width=True,
        ):
            st.session_state.active_conversation_id = conversation_id
            st.rerun()

    st.divider()
    st.caption(
        "Chats are stored as local files. Visitors to one shared deployment "
        "can see the same chat history."
    )

active_id = st.session_state.active_conversation_id
conversation = st.session_state.conversations[active_id]

if st.button("Delete this chat", type="secondary"):
    chat_file = CHAT_DIR / f"{active_id}.json"
    chat_file.unlink(missing_ok=True)
    del st.session_state.conversations[active_id]

    if st.session_state.conversations:
        st.session_state.active_conversation_id = next(
            iter(st.session_state.conversations)
        )
    else:
        start_conversation()

    st.rerun()

for message in conversation["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_message = st.chat_input("Send a message")
if user_message:
    conversation["messages"].append(
        {"role": "user", "content": user_message}
    )
    if conversation["title"] == "New chat":
        conversation["title"] = user_message[:40]
    save_conversation(conversation)

    with st.chat_message("user"):
        st.write(user_message)

    api_key = get_api_key()
    if not api_key:
        st.error(
            "OpenRouter API key not found. Set OPENROUTER_API_KEY in your "
            "environment or Streamlit secrets, then try again."
        )
    else:
        recent_messages = conversation["messages"][-context_limit:]
        messages = [
            {"role": "system", "content": st.session_state.system_prompt},
            *recent_messages,
        ]
        client = OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )
        request_options = {
            "model": MODELS[model_name],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }

        with st.spinner("Thinking..."):
            try:
                if stream_responses:
                    with st.chat_message("assistant"):
                        assistant_message = st.write_stream(
                            read_stream(
                                client.chat.completions.create(
                                    **request_options,
                                    stream=True,
                                )
                            )
                        )
                else:
                    response = client.chat.completions.create(
                        **request_options,
                        stream=False,
                    )
                    if response.choices:
                        assistant_message = response.choices[0].message.content
                    else:
                        assistant_message = None
            except APIError as error:
                status_code = getattr(error, "status_code", None)
                if status_code is None:
                    st.error(
                        "OpenRouter request failed. Check your connection, "
                        "API key, and selected model."
                    )
                else:
                    st.error(
                        f"OpenRouter request failed (HTTP {status_code}). "
                        "Check your API key and selected model."
                    )
            else:
                if not isinstance(assistant_message, str) or not assistant_message:
                    st.error("OpenRouter returned no text response.")
                else:
                    conversation["messages"].append(
                        {
                            "role": "assistant",
                            "content": assistant_message,
                        }
                    )
                    save_conversation(conversation)
                    if not stream_responses:
                        with st.chat_message("assistant"):
                            st.write(assistant_message)
