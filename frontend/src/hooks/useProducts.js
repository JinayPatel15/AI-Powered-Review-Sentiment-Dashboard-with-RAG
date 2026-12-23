import { useCallback, useEffect, useState } from "react";
import { getProducts } from "@/lib/api";

// Loads product sentiment breakdown sorted by pct_positive descending.
export function useProducts(refreshKey = 0) {
  const [data, setData] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const result = await getProducts();
      setData(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load products.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load, refreshKey]);

  return { data, loading, error, retry: load };
}
