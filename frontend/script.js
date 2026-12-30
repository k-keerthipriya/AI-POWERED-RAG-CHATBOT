const API_URL = "http://127.0.0.1:8000";

const chatBox = document.getElementById("chatBox");
const questionInput = document.getElementById("questionInput");
const sendButton = document.getElementById("sendButton");

function addMessage(message, className) {
    const div = document.createElement("div");
    div.className = className;
    div.textContent = message;

    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;

    return div;
}

async function uploadDocument() {
    const fileInput = document.getElementById("fileInput");
    const status = document.getElementById("uploadStatus");
    const button = document.getElementById("uploadButton");

    if (!fileInput.files.length) {
        status.textContent = "Please select a PDF or TXT file.";
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    button.disabled = true;
    status.textContent = "Uploading and processing document...";

    try {
        const response = await fetch(`${API_URL}/upload`, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Upload failed");
        }

        status.textContent =
            `${data.message}. Chunks created: ${data.chunks_created}`;

        fileInput.value = "";

    } catch (error) {
        status.textContent = "Error: " + error.message;
    } finally {
        button.disabled = false;
    }
}

async function sendMessage() {
    const question = questionInput.value.trim();

    if (!question) return;

    addMessage("You: " + question, "user-message");

    questionInput.value = "";
    sendButton.disabled = true;

    const loadingMessage = addMessage("Thinking...", "bot-message");

    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ question })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Chat request failed");
        }

        loadingMessage.textContent = "Bot: " + data.answer;

        // Display retrieved document sources
        if (data.sources && data.sources.length > 0) {
            const sourceHeading = document.createElement("div");
            sourceHeading.className = "source-heading";
            sourceHeading.textContent = "Sources:";
            chatBox.appendChild(sourceHeading);

            data.sources.forEach((source, index) => {
                const sourceDiv = document.createElement("div");
                sourceDiv.className = "source-message";
                sourceDiv.textContent = `${index + 1}. ${source}`;
                chatBox.appendChild(sourceDiv);
            });
        }

    } catch (error) {
        loadingMessage.textContent = "Error: " + error.message;
    } finally {
        sendButton.disabled = false;
        chatBox.scrollTop = chatBox.scrollHeight;
    }
}

document.getElementById("uploadButton")
    .addEventListener("click", uploadDocument);

sendButton.addEventListener("click", sendMessage);

questionInput.addEventListener("keydown", function(event) {
    if (event.key === "Enter") {
        sendMessage();
    }
});

