from contextlib import contextmanager
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import streamlit as st


API_URL = os.environ.get("NIMBUS_API_URL", "http://127.0.0.1:8043").rstrip("/")
SERVICES = {"upload": "Загрузка", "search": "Поиск", "auth": "Вход"}


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@contextmanager
def api_response(method, path, body=None, *, token=None, timeout=35):
    if token is None:
        token = st.session_state["token"]
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode()
    request = Request(API_URL + path, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            yield response
    except HTTPError as error:
        try:
            detail = json.load(error).get("detail")
        except (ValueError, AttributeError):
            detail = None
        raise ApiError(error.code, detail if isinstance(detail, str) else f"Ошибка API ({error.code})") from error
    except (URLError, TimeoutError) as error:
        raise ApiError(503, "API NimbusDesk недоступно или не успело ответить") from error


def api(method, path, body=None, *, token=None):
    with api_response(method, path, body, token=token) as response:
        return None if response.status == 204 else json.load(response)


TURN_STATUS = {
    "running": "Запрос выполняется",
    "cancelled": "Запрос отменён после разрыва соединения",
    "timed_out": "Время обработки истекло",
    "dependency_error": "Модель или один из сервисов временно недоступны",
}


def stream_reply(path, message):
    progress = st.empty()
    answer = st.empty()
    activity = ["Агент отвечает…"]
    progress.caption(activity[0])
    text = ""
    event = None
    data = None
    with api_response("POST", path + "/stream", {"message": message}, timeout=75) as response:
        for raw in response:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
            elif not line and event and data is not None:
                if event == "progress":
                    phase = data["phase"]
                    if phase == "model":
                        activity.append("Агент обрабатывает запрос…")
                    elif phase == "tool":
                        activity.append(f'Вызов инструмента: {data["name"]}')
                        text = ""
                        answer.empty()
                    elif phase == "tool_result":
                        activity.append(f'{data["name"]}: {data["status"]}')
                    progress.text("\n".join(activity))
                elif event == "heartbeat" and not text:
                    progress.text("\n".join(activity))
                elif event == "text":
                    text += data["delta"]
                    answer.markdown(text)
                elif event == "done":
                    progress.empty()
                    if data["status"] == "completed":
                        answer.markdown(data["result"]["answer"])
                    else:
                        answer.warning(data["message"])
                    return
                event, data = None, None
    raise ApiError(503, "Соединение прервалось до получения результата. Проверьте историю диалога.")


def sign_in():
    st.title("NimbusDesk")
    with st.form("login", clear_on_submit=True):
        token = st.text_input("Учебный токен NimbusDesk", type="password").strip()
        submitted = st.form_submit_button("Войти", type="primary")
    if submitted and token:
        try:
            api("GET", "/account", token=token)
        except ApiError as error:
            st.error("Проверьте токен NimbusDesk" if error.status == 401 else str(error))
        else:
            st.session_state["token"] = token
            st.rerun()


def account_panel(account):
    with st.sidebar:
        st.header(account["name"])
        st.text(f'Тенант: {account["tenant_id"]}')
        st.text(f'Регион: {account["region"]}')
        st.text(f'Тариф: {account["plan"]}')
        st.metric("Хранилище", f'{account["storage_used_gib"]} / {account["storage_limit_gib"]} ГиБ')
        if st.button("Выйти"):
            st.session_state.clear()
            st.rerun()


def show_proposal(proposal, key):
    proposal_id = proposal["proposal_id"]
    st.write(proposal["subject"])
    st.text(proposal["description"])
    st.caption(f'{SERVICES.get(proposal["service_id"], proposal["service_id"])} · {proposal["priority"]}')
    confirmed = st.session_state.get("confirmed_tickets", {}).get(proposal_id)
    if confirmed:
        st.success(f'Создан тикет {confirmed["ticket_id"]}')
    elif st.button("Подтвердить отправку", key=key, type="primary"):
        ticket = api("POST", f"/ticket-proposals/{proposal_id}/confirm")
        st.session_state.setdefault("confirmed_tickets", {})[proposal_id] = ticket
        st.rerun()


def chats():
    st.header("Чаты")
    if st.button("Новый чат", type="primary"):
        dialog = api("POST", "/dialogs")
        st.session_state["active_dialog"] = dialog["dialog_id"]
        st.session_state["dialog_select"] = dialog["dialog_id"]
        st.rerun()

    dialogs = api("GET", "/dialogs")
    if not dialogs:
        st.info("Создайте чат, чтобы начать разговор.")
        return

    titles = {row["dialog_id"]: row["title"] for row in dialogs}
    options = list(titles)
    active = st.session_state.get("active_dialog")
    dialog_id = st.selectbox(
        "Диалог", options,
        index=options.index(active) if active in options else 0,
        format_func=lambda value: f"{titles[value]} · {value[:8]}",
        key="dialog_select",
    )
    st.session_state["active_dialog"] = dialog_id
    path = f"/dialogs/{dialog_id}/messages"
    turns = api("GET", path)
    for turn in turns:
        with st.chat_message("user"):
            st.text(turn["question"])
        if turn["status"] == "completed":
            result = turn["result"]
            with st.chat_message("assistant"):
                st.markdown(result["answer"])
                if result["sources"]:
                    st.caption("Источники: " + ", ".join(
                        f'{source["document_id"]} v{source["version"]}' for source in result["sources"]
                    ))
                if result["tools"]:
                    with st.expander("Вызовы инструментов"):
                        st.json(result["tools"])
        else:
            st.caption(TURN_STATUS.get(turn["status"], "Ответ не получен."))

    if turns and turns[-1]["result"] and turns[-1]["result"]["proposal"]:
        with st.expander("Черновик обращения", expanded=True):
            show_proposal(turns[-1]["result"]["proposal"], "chat_confirm")

    pending = st.container()
    message = st.chat_input("Сообщение агенту", key=f"message_{dialog_id}", max_chars=8000)
    if message and (message := message.strip()):
        with pending:
            with st.chat_message("user"):
                st.text(message)
            with st.chat_message("assistant"):
                stream_reply(path, message)
        st.rerun()


def facts():
    st.header("Память")
    with st.form("new_fact", clear_on_submit=True):
        text = st.text_input("Что запомнить", max_chars=1000).strip()
        submitted = st.form_submit_button("Сохранить факт", type="primary")
    if submitted and text:
        api("POST", "/memory/facts", {"text": text})
        st.rerun()

    rows = api("GET", "/memory/facts")
    if not rows:
        st.info("Сохранённых фактов пока нет.")
    for row in rows:
        content, action = st.columns([4, 1])
        content.text(row["text"])
        if action.button("Удалить", key=f'fact_{row["fact_id"]}'):
            api("DELETE", f'/memory/facts/{row["fact_id"]}')
            st.rerun()


def tickets():
    st.header("Тикеты")
    with st.expander("Новый тикет"):
        with st.form("new_ticket"):
            service = st.selectbox("Сервис", list(SERVICES), format_func=SERVICES.get)
            subject = st.text_input("Тема", max_chars=200).strip()
            description = st.text_area("Описание", max_chars=4000).strip()
            priority = st.selectbox("Приоритет", ["P3", "P2", "P1"])
            submitted = st.form_submit_button("Подготовить черновик", type="primary")
        if submitted and subject and description:
            st.session_state["manual_proposal"] = api("POST", "/ticket-proposals", {
                "service_id": service, "subject": subject, "description": description, "priority": priority,
            })
    if proposal := st.session_state.get("manual_proposal"):
        st.subheader("Черновик")
        show_proposal(proposal, "manual_confirm")

    rows = api("GET", "/tickets")
    if not rows:
        st.info("Тикетов пока нет.")
    for row in rows:
        with st.expander(f'{row["ticket_id"]} · {row["subject"]}'):
            st.text(row["description"])
            st.caption(f'{row["status"]} · {row["priority"]}')
            if st.button("Удалить тикет", key=f'ticket_{row["ticket_id"]}'):
                api("DELETE", f'/tickets/{row["ticket_id"]}')
                st.rerun()


def main():
    st.set_page_config(page_title="NimbusDesk", layout="wide")
    if "token" not in st.session_state:
        sign_in()
        return

    try:
        account_panel(api("GET", "/account"))
        page = st.sidebar.radio("Раздел", ["Чаты", "Память", "Тикеты"])
        {"Чаты": chats, "Память": facts, "Тикеты": tickets}[page]()
    except ApiError as error:
        if error.status == 401:
            st.session_state.clear()
            st.rerun()
        st.error(str(error))


main()
