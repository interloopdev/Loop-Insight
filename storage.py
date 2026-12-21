"""Saves chats to disk: one JSON file per chat in data/chats/."""
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

CHATS_DIR = Path(__file__).parent / "data" / "chats"
MAX_TITLE_LENGTH = 60
_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


def new_chat_id():
    return uuid.uuid4().hex


def _path(chat_id):
    if not _ID_PATTERN.fullmatch(chat_id or ""):
        raise ValueError("Invalid chat id")
    return CHATS_DIR / f"{chat_id}.json"


def _now():
    return datetime.now().isoformat(timespec="seconds")


def make_title(text, max_length=40):
    text = " ".join(text.split())
    if not text:
        return "New chat"
    return text if len(text) <= max_length else text[:max_length].rstrip() + "..."


def _write(chat_id, chat):
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    target = _path(chat_id)
    temp = target.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as file:
        json.dump(chat, file, ensure_ascii=False, indent=2)
    temp.replace(target)


def load_chat(chat_id):
    try:
        with open(_path(chat_id), encoding="utf-8") as file:
            chat = json.load(file)
        if isinstance(chat, dict) and isinstance(chat.get("messages"), list):
            return chat
    except (OSError, ValueError):
        pass
    return None


def save_chat(chat_id, messages):
    existing = load_chat(chat_id)
    first_user = next((m["content"] for m in messages if m["role"] == "user"), "")
    chat = {
        "id": chat_id,
        "title": (existing or {}).get("title") or make_title(first_user),
        "created": (existing or {}).get("created") or _now(),
        "updated": _now(),
        "messages": messages,
    }
    _write(chat_id, chat)


def rename_chat(chat_id, new_title):
    title = " ".join((new_title or "").split())[:MAX_TITLE_LENGTH].strip()
    chat = load_chat(chat_id)
    if not chat or not title:
        return False
    chat["title"] = title
    _write(chat_id, chat)
    return True


def list_chats():
    chats = []
    if CHATS_DIR.exists():
        for file in CHATS_DIR.glob("*.json"):
            chat = load_chat(file.stem)
            if chat:
                chats.append({
                    "id": file.stem,
                    "title": chat.get("title") or "New chat",
                    "updated": chat.get("updated") or "",
                })
    chats.sort(key=lambda item: item["updated"], reverse=True)
    return chats


def delete_chat(chat_id):
    try:
        _path(chat_id).unlink(missing_ok=True)
    except (OSError, ValueError):
        pass
