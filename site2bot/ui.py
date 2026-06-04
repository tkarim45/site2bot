"""Gradio chat interface with streaming responses and optional voice input."""

from __future__ import annotations

import gradio as gr

from . import voice
from .rag import RagChat

_CSS = """
.gradio-container { max-width: 860px !important; margin: auto; }
footer { display: none !important; }
"""


def launch(chat: RagChat, site_name: str, port: int = 7860, share: bool = False) -> None:
    voice_enabled = voice.available()

    def respond(message, history, audio):
        if audio is not None and voice_enabled:
            sr, data = audio
            message = voice.transcribe(sr, data) or message
        if not message or not message.strip():
            yield history, "", None
            return

        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]
        for piece in chat.ask(message.strip()):
            history[-1]["content"] += piece
            yield history, "", None

        urls = chat.sources(message.strip())
        if urls and "I don't have information" not in history[-1]["content"]:
            links = " · ".join(f"[{u.split('//')[-1][:60]}]({u})" for u in urls[:3])
            history[-1]["content"] += f"\n\n<sub>Sources: {links}</sub>"
            yield history, "", None

    def clear():
        chat.reset()
        return [], "", None

    with gr.Blocks(css=_CSS, title=f"site2bot — {site_name}") as demo:
        gr.Markdown(f"## 🤖 Chat with **{site_name}**")
        gr.Markdown("Answers come only from the site's content — no made-up facts.")

        chatbot = gr.Chatbot(type="messages", height=520, show_label=False)
        with gr.Row():
            textbox = gr.Textbox(
                placeholder="Ask anything about this site…", show_label=False, scale=5
            )
            audio = (
                gr.Audio(sources=["microphone"], type="numpy", label="🎤", scale=2)
                if voice_enabled
                else gr.State(None)
            )
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            reset = gr.Button("Clear chat")

        inputs = [textbox, chatbot, audio]
        outputs = [chatbot, textbox, audio]
        textbox.submit(respond, inputs, outputs)
        send.click(respond, inputs, outputs)
        reset.click(clear, None, outputs)

    demo.launch(server_port=port, share=share, show_api=False)
