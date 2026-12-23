import { useEffect } from "react";

// Keeps the minimal warm light palette active at all times.
export function useTheme() {
  useEffect(() => {
    document.documentElement.classList.remove("dark");
  }, []);

  return { theme: "light", isDark: false, toggleTheme: () => {} };
}
