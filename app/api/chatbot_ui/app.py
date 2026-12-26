import streamlit as st
import requests
from core.config import config

st.set_page_config(
    page_title="Ecommerce Chatbot",
    layout="wide",
    initial_sidebar_state="expanded",
)

def api_call(method, url, **kwargs):

    def _show_error_popup(message):
        st.session_state["error_popup"] = {
            "visible": True,
            "message": message,
        }

    try:
        response = getattr(requests, method)(url, **kwargs)

        try:
            response_data = response.json()
        except requests.exceptions.JSONDecodeError:
            response_data = {
                "message": "Invalid JSON response from the server."
            }

        if response.ok:
            return True, response_data

        # Show backend error
        error_message = response_data.get(
            "message",
            f"Request failed with status code {response.status_code}"
        )
        _show_error_popup(error_message)

        return False, response_data

    except requests.exceptions.ConnectionError:
        message = "Connection error. Please check your network connection."
        _show_error_popup(message)
        return False, {"message": message}

    except requests.exceptions.Timeout:
        message = "Request timed out. Please try again later."
        _show_error_popup(message)
        return False, {"message": message}

    except Exception as e:
        message = f"An error occurred: {str(e)}"
        _show_error_popup(message)
        return False, {"message": message}

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! How can I assist you today?"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if "used_context" not in st.session_state:
    st.session_state.used_context = []


with st.sidebar:
    suggestions_tab, = st.tabs(["Suggestions"])

    with suggestions_tab:
        if st.session_state.used_context:
            for item in st.session_state.used_context:
                st.caption(item.get("description") or "No description")

                image_url = item.get("image_url")
                if image_url:
                    st.image(image_url, width=250)

                price = item.get("price")
                if price is not None:
                    st.caption(f"Price: {price:.2f} USD")
                else:
                    st.caption("Price unavailable")

                st.divider()
        else:
            st.info("No suggestions yet")

# ---------------- Chat History ----------------

if prompt := st.chat_input("Hello! How can I assist you today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        status, output = api_call(
            "post",
            f"{config.API_URL}/rag",
            json={"query": prompt}
        )

        if status:
            answer = output.get("answer", "No answer returned by the server.")
            used_context = output.get("used_context", [])

            st.session_state.used_context = used_context

            st.write(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        else:
            error_message = output.get(
                "message",
                "Something went wrong with the backend."
            )

            st.error(error_message)

            st.session_state.messages.append({
                "role": "assistant",
                "content": f"❌ {error_message}"
            })

    st.rerun()