import { cn } from "@/lib/utils";

function Skeleton({ className, ...props }) {
  return (
    <div
      className={cn("animate-pulse rounded-lg bg-[#EAE8E0]", className)}
      aria-hidden="true"
      {...props}
    />
  );
}

export { Skeleton };
