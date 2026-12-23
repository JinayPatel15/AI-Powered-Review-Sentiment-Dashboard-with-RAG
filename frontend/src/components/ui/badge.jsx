import * as React from "react";
import { cva } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-[6px] border px-2 py-0.5 text-[11.5px] font-medium leading-tight",
  {
    variants: {
      variant: {
        default: "border-[#647653]/30 bg-[#647653]/10 text-[#465339]",
        secondary: "border-border bg-secondary text-foreground/80",
        outline: "border-border bg-card text-muted-foreground",
        positive: "border-[#647653]/30 bg-[#647653]/10 text-[#465339]",
        neutral: "border-[#8C8B82]/35 bg-[#8C8B82]/10 text-[#4E4F49]",
        negative: "border-[#C47B63]/40 bg-[#C47B63]/12 text-[#8E4731]",
      },
    },
    defaultVariants: {
      variant: "default",
    },
  },
);

function Badge({ className, variant, ...props }) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
