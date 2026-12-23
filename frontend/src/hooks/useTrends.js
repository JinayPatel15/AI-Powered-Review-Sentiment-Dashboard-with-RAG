import { useCallback, useEffect, useState } from "react";
import { getTrends } from "@/lib/api";

// Loads sentiment trends per period (returns [] in live mode until /api/trends exists).
export function useTrends(product, refreshKey = 0) {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await getTrends(product);
      setData(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load trends.");
    } finally {
      setLoading(false);
    }
  }, [product]);

  useEffect(() => {
    void load();
  }, [load, refreshKey]);

  return { data, loading, error, retry: load };
}
