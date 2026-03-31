const form = document.getElementById("ask-form");
const questionInput = document.getElementById("question");
const topKInput = document.getElementById("top_k");
const messages = document.getElementById("messages");

function appendMessage(role, text, meta = "") {
  const div = document.createElement("div");
  div.className = `message ${role}`;

  const textNode = document.createElement("div");
  textNode.textContent = text;
  div.appendChild(textNode);

  if (meta) {
    const metaNode = document.createElement("span");
    metaNode.className = "meta";
    metaNode.textContent = meta;
    div.appendChild(metaNode);
  }

  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

appendMessage("bot", "Hi! Ask me anything about GRIET based on the indexed website content.");

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const question = questionInput.value.trim();
  const top_k = Number(topKInput.value || 5);

  if (!question) {
    return;
  }

  appendMessage("user", question);
  questionInput.value = "";

  try {
    const response = await fetch("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, top_k }),
    });

    if (!response.ok) {
      const err = await response.json();
      appendMessage("bot", "Unable to answer right now.", `Error: ${err.detail || response.statusText}`);
      return;
    }

    const data = await response.json();
    const primary = data.primary_source
      ? `${data.primary_source.source} (${data.primary_source.section || "no section"})`
      : "no source";

    appendMessage("bot", data.answer, `Confidence: ${data.confidence} | Source: ${primary}`);
  } catch (error) {
    appendMessage("bot", "Network error while contacting API.", String(error));
  }
});
