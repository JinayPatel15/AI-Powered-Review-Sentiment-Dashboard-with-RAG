import { useCallback, useState } from "react";
import { askReviews } from "@/lib/api";

export const MAX_QUESTION_LENGTH = 300;
const MAX_HISTORY = 5;

// Manages RAG Q&A submission, loading/error states, and last 5 questions.
export function useAsk(product = "") {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [lastQuestion, setLastQuestion] = useState("");
  const [history, setHistory] = useState([]);

  const submit = useCallback(
    async (rawQuestion) => {
      const question = rawQuestion.trim().slice(0, MAX_QUESTION_LENGTH);
      if (!question) return;

      setLoading(true);
      setError(null);
      setLastQuestion(question);

      try {
        const response = await askReviews(question, product);
        setResult(response);
        setHistory((prev) => {
          const entry = {
            question,
            product,
            result: response,
            timestamp: Date.now(),
          };
          const deduped = prev.filter((item) => item.question !== question);
          return [entry, ...deduped].slice(0, MAX_HISTORY);
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to get an answer.");
      } finally {
        setLoading(false);
      }
    },
    [product],
  );

  const selectHistoryItem = useCallback((entry) => {
    setLastQuestion(entry.question);
    setResult(entry.result);
    setError(null);
  }, []);

  const retry = useCallback(() => {
    if (lastQuestion) {
      void submit(lastQuestion);
    }
  }, [lastQuestion, submit]);

  const reset = useCallback(() => {
    setResult(null);
    setLoading(false);
    setError(null);
    setLastQuestion("");
    setHistory([]);
  }, []);

  return {
    result,
    loading,
    error,
    lastQuestion,
    history,
    submit,
    selectHistoryItem,
    retry,
    reset,
  };
}
