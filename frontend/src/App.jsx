import React, { useEffect, useState } from "react";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export default function App() {
  const [tab, setTab] = useState("dashboard");
  const [docs, setDocs] = useState([]);
  const [selectedDocs, setSelectedDocs] = useState([]);
  const [sessionId] = useState(() => `sess_${Date.now()}`);
  const [messages, setMessages] = useState([]);
  const [query, setQuery] = useState("");
  const [lastTrace, setLastTrace] = useState(null);
  const [evalRuns, setEvalRuns] = useState([]);
  const [loading, setLoading] = useState(false);

  const fetchDocs = async () => {
    const res = await fetch(`${API_BASE}/api/documents`);
    if (res.ok) setDocs(await res.json());
  };

  const fetchEval = async () => {
    const res = await fetch(`${API_BASE}/api/evaluation/metrics`);
    if (res.ok) setEvalRuns(await res.json());
  };

  useEffect(() => {
    fetchDocs();
    fetchEval();
  }, []);

  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    await fetch(`${API_BASE}/api/documents/upload`, { method: "POST", body: form });
    setTimeout(fetchDocs, 1000);
  };

  const handleDelete = async (id) => {
    await fetch(`${API_BASE}/api/documents/${id}`, { method: "DELETE" });
    fetchDocs();
  };

  const handleChat = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setMessages((m) => [...m, { role: "user", content: query }]);
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, session_id: sessionId, document_ids: selectedDocs.length ? selectedDocs : null }),
    });
    const data = await res.json();
    setMessages((m) => [...m, { role: "assistant", content: data.answer, sources: data.sources }]);
    setLastTrace(data);
    setQuery("");
    setLoading(false);
  };

  const navBtn = (id, label) => (
    <button
      onClick={() => setTab(id)}
      style={{
        padding: "8px 14px",
        background: tab === id ? "#3b82f6" : "#1e293b",
        color: "#f8fafc",
        border: "none",
        borderRadius: 6,
        cursor: "pointer",
      }}
    >
      {label}
    </button>
  );

  return (
    <div style={{ maxWidth: 1100, margin: "0 auto", padding: 24 }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 24 }}>
        <h1 style={{ margin: 0 }}>DocuRAG 2.0</h1>
        <div style={{ display: "flex", gap: 8 }}>
          {navBtn("dashboard", "Dashboard")}
          {navBtn("documents", "Documents")}
          {navBtn("chat", "AI Chat")}
          {navBtn("inspector", "Retrieval Inspector")}
          {navBtn("evaluation", "Evaluation")}
        </div>
      </header>

      {tab === "dashboard" && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 16 }}>
          <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
            <h3>Total Documents</h3>
            <p style={{ fontSize: 28, margin: 0 }}>{docs.length}</p>
          </div>
          <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
            <h3>Indexed Documents</h3>
            <p style={{ fontSize: 28, margin: 0 }}>{docs.filter((d) => d.status === "indexed").length}</p>
          </div>
          <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
            <h3>Evaluation Runs</h3>
            <p style={{ fontSize: 28, margin: 0 }}>{evalRuns.length}</p>
          </div>
        </div>
      )}

      {tab === "documents" && (
        <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
          <h2>Document Management</h2>
          <input type="file" accept=".pdf,.docx,.txt" onChange={handleUpload} style={{ marginBottom: 16 }} />
          <table style={{ width: "100%", borderCollapse: "collapse" }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid #334155" }}>
                <th>Select</th><th>Filename</th><th>Type</th><th>Pages</th><th>Chunks</th><th>Status</th><th>Action</th>
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr key={d.id} style={{ borderBottom: "1px solid #334155" }}>
                  <td>
                    <input
                      type="checkbox"
                      checked={selectedDocs.includes(d.id)}
                      onChange={() =>
                        setSelectedDocs((prev) =>
                          prev.includes(d.id) ? prev.filter((x) => x !== d.id) : [...prev, d.id]
                        )
                      }
                    />
                  </td>
                  <td>{d.filename}</td><td>{d.file_type}</td><td>{d.page_count}</td><td>{d.chunk_count}</td><td>{d.status}</td>
                  <td><button onClick={() => handleDelete(d.id)}>Delete</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {tab === "chat" && (
        <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
          <h2>AI Chat</h2>
          <div style={{ minHeight: 280, marginBottom: 16 }}>
            {messages.map((m, i) => (
              <div key={i} style={{ marginBottom: 12, padding: 12, background: "#0f172a", borderRadius: 6 }}>
                <strong>{m.role.toUpperCase()}:</strong> {m.content}
                {m.sources?.length > 0 && (
                  <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 6 }}>
                    Sources: {m.sources.map((s) => `${s.source_id} ${s.filename} (p.${s.page_number})`).join(", ")}
                  </div>
                )}
              </div>
            ))}
          </div>
          <form onSubmit={handleChat} style={{ display: "flex", gap: 8 }}>
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Ask a question about your documents..."
              style={{ flex: 1, padding: 10, borderRadius: 6, border: "1px solid #334155", background: "#0f172a", color: "#fff" }}
            />
            <button type="submit" disabled={loading} style={{ padding: "10px 18px", background: "#3b82f6", color: "#fff", border: "none", borderRadius: 6 }}>
              {loading ? "Thinking..." : "Send"}
            </button>
          </form>
        </div>
      )}

      {tab === "inspector" && (
        <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
          <h2>Retrieval Inspector</h2>
          <pre style={{ whiteSpace: "pre-wrap", background: "#0f172a", padding: 12, borderRadius: 6 }}>
            {lastTrace ? JSON.stringify(lastTrace, null, 2) : "Run a chat query to inspect retrieval trace."}
          </pre>
        </div>
      )}

      {tab === "evaluation" && (
        <div style={{ background: "#1e293b", padding: 20, borderRadius: 8 }}>
          <h2>Evaluation Dashboard</h2>
          <pre style={{ whiteSpace: "pre-wrap", background: "#0f172a", padding: 12, borderRadius: 6 }}>
            {JSON.stringify(evalRuns, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
}
