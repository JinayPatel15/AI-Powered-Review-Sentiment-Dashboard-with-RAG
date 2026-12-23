import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { MotionConfig } from "framer-motion";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./index.css";
import App from "./App";

// Respect OS prefers-reduced-motion across every Framer Motion animation
createRoot(document.getElementById("root")).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
      <TooltipProvider delayDuration={150}>
        <App />
      </TooltipProvider>
    </MotionConfig>
  </StrictMode>,
);
