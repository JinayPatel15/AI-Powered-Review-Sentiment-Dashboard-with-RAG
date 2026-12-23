import { useCallback, useEffect, useState } from "react";
import { getStats } from "@/lib/api";

// Loads KPI totals and sentiment counts/percentages for the active product filter.
export function useStats(product, refreshKey = 0) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await getStats(product);
      setData(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load stats.");
    } finally {
      setLoading(false);
    }
  }, [product]);

  useEffect(() => {
    void load();
  }, [load, refreshKey]);

  return { data, loading, error, retry: load };
}
