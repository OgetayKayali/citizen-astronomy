# AI Assistant

Open **AI Assistant** between **Research Network** and **Tutorials** on the Home top bar. In a science workspace, choose **Tools** → **AI Assistant** or press **Ctrl+Shift+A**. The chat opens alongside the current page. Ask a question about CAst and press **Enter** to send it.

## Set up a provider, API key and model

1. If the chat asks for setup, click **Open AI Settings**. You can also open **Settings** → **AI Assistant**. If prompted for a workspace, select a valid workspace folder first.
2. Choose the **Provider** you use. If the provider needs an API key, obtain it from your provider account and enter it in **API Key**. Keep keys and passwords out of chat. Research Network membership is separate.
3. For an OpenAI-compatible server, check **Server Address**. A local server may work without a key. Leave the address blank for OpenAI.
4. Click **Load Models** and select a model, or type its exact identifier in **Model**. Choose one that supports tool calling so the assistant can search the guides.
5. Review **What is sent** and click **Save**. Return to the sidebar. The setup notice disappears and **Ask AI** becomes available.

If the notice persists, check that the model and key belong to the selected provider. If **Load Models** fails, check your connection, provider access and server address. **Remove Saved Key** removes the selected provider's stored key when you save.

## Ask a question about CAst

Select a starter question to place it in the message box. Edit it or type your own. Include the mode, what you are trying to do and what you see. For example, ask “In Differential Photometry, how do I choose comparison stars?” or “How can I use Research Network for just one batch?”

Press **Enter** to send or **Shift+Enter** for a new line. For how-to questions the assistant searches the built-in guides. Ask it to name the section or explain a step in more detail. The **Tutorials** button opens illustrated lessons in your browser.

## Continue or start over

- Close the sidebar and reopen it during the same session to continue. Use **New Chat** to forget the current conversation and start over.
- Use **Stop** or **Esc** to interrupt a running answer.
- The controls under the message box let you change the model or reasoning effort. Higher effort can take longer and use more tokens.

## What the provider receives

The chosen provider receives your messages and any file paths, image header values and CAst results the assistant looks up to answer you. CAst does not send image pixels to the assistant provider. Provider charges may apply. Review any proposed action before approving it.
