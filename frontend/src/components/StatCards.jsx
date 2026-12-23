import { useEffect, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import { Card, CardContent } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";

function CountUp({ value, decimals = 0, suffix = "" }) {
  const prefersReduced = useReducedMotion();
  const [display, setDisplay] = useState(prefersReduced ? value : 0);

  useEffect(() => {
    if (prefersReduced) {
      setDisplay(value);
      return;
    }
    const start = performance.now();
    const duration = 500;
    let rafId = 0;

    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 3);
      setDisplay(value * eased);
      if (progress < 1) rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [value, prefersReduced]);

  return (
    <span className="metric-num">
      {decimals > 0 ? display.toFixed(decimals) : Math.round(display).toLocaleString()}
      {suffix}
    </span>
  );
}

export function StatCards({ stats, loading }) {
  if (loading) {
    return (
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4" aria-label="Loading metrics">
        {[0, 1, 2, 3].map((idx) => (
          <Card key={idx}>
            <CardContent className="space-y-3 p-5">
              <Skeleton className="h-3.5 w-20" />
              <Skeleton className="h-7 w-16" />
              <Skeleton className="h-1.5 w-full" />
            </CardContent>
          </Card>
        ))}
      </section>
    );
  }

  const total = stats?.total ?? 0;
  const pctPos = stats?.percentages?.positive ?? 0;
  const pctNeu = stats?.percentages?.neutral ?? 0;
  const pctNeg = stats?.percentages?.negative ?? 0;
  const analyzedPct = total > 0 ? Math.round(((stats?.analyzed ?? 0) / total) * 100) : 0;

  const cards = [
    { label: "Total", value: total, decimals: 0, suffix: "", progress: analyzedPct, barColor: "#252822" },
    { label: "Positive", value: pctPos, decimals: 1, suffix: "%", progress: pctPos, barColor: "#647653" },
    { label: "Neutral", value: pctNeu, decimals: 1, suffix: "%", progress: pctNeu, barColor: "#8C8B82" },
    { label: "Negative", value: pctNeg, decimals: 1, suffix: "%", progress: pctNeg, barColor: "#C47B63" },
  ];

  return (
    <section
      className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
      aria-label="Sentiment metrics"
    >
      {cards.map((item, idx) => (
        <motion.div
          key={item.label}
          initial={{ opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25, delay: idx * 0.04 }}
        >
          <Card className="h-full">
            <CardContent className="p-5">
              <span className="text-[13px] font-medium text-muted-foreground">{item.label}</span>
              <div className="mt-2.5 text-[28px] font-semibold leading-none tracking-tight text-foreground">
                <CountUp value={item.value} decimals={item.decimals} suffix={item.suffix} />
              </div>
              <div className="mt-4 h-1.5 w-full overflow-hidden rounded-[4px] bg-secondary">
                <div
                  className="h-full transition-all duration-500"
                  style={{
                    width: `${Math.max(0, Math.min(100, item.progress))}%`,
                    backgroundColor: item.barColor,
                  }}
                />
              </div>
            </CardContent>
          </Card>
        </motion.div>
      ))}
    </section>
  );
}
