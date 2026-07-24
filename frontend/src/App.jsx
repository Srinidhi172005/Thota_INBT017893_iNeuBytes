import { Activity, AlertCircle, BarChart3, CheckCircle2, Send } from "lucide-react";
import { useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

function App() {
  const [text, setText] = useState("The app is clean, fast, and surprisingly useful.");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function analyze(endpoint = "predict") {
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const response = await fetch(`${API_URL}/${endpoint}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || "Request failed");
      setResult(payload);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const positive = result?.sentiment === "positive";

  return (
    <main className="shell">
      <section className="workspace">
        <div className="panel input-panel">
          <div className="topline">
            <Activity size={18} />
            <span>Sentiment Analysis Web App</span>
          </div>
          <h1>Review Intelligence Console</h1>
          <textarea value={text} onChange={(event) => setText(event.target.value)} />
          <div className="actions">
            <button onClick={() => analyze("predict")} disabled={loading}>
              <Send size={17} />
              Analyze
            </button>
            <button className="secondary" onClick={() => analyze("recommend")} disabled={loading}>
              <BarChart3 size={17} />
              Recommend
            </button>
          </div>
          {error && (
            <div className="error">
              <AlertCircle size={17} />
              {error}
            </div>
          )}
        </div>

        <div className="panel result-panel">
          <div className="metric-row">
            <div>
              <span className="label">Model</span>
              <strong>{result?.model || "Logistic Regression / SVM"}</strong>
            </div>
            <div>
              <span className="label">Confidence</span>
              <strong>{result ? `${Math.round(result.confidence * 100)}%` : "--"}</strong>
            </div>
          </div>
          <div className={`verdict ${result ? (positive ? "positive" : "negative") : ""}`}>
            {result ? (
              <>
                <CheckCircle2 size={34} />
                <span>{result.sentiment}</span>
              </>
            ) : (
              <span>Awaiting analysis</span>
            )}
          </div>
          <div className="cleaned">
            <span className="label">Cleaned Tokens</span>
            <p>{result?.cleaned_text || "Preprocessed text will appear here after prediction."}</p>
          </div>
          {result?.recommendation && <div className="recommendation">{result.recommendation}</div>}
        </div>
      </section>
    </main>
  );
}

createRoot(document.getElementById("root")).render(<App />);
