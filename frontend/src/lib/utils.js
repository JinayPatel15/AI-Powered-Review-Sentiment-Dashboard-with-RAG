import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";

// Merges Tailwind classes cleanly so conditional overrides never conflict
export function cn(...inputs) {
  return twMerge(clsx(inputs));
}
