import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { TrendingUp } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";

const SERIES = [
  { key: "positive", label: "Positive", color: "#647653", fillOpacity: 0.14 },
  { key: "neutral", label: "Neutral", color: "#8C8B82", fillOpacity: 0.1 },
  { key: "negative", label: "Negative", color: "#C47B63", fillOpacity: 0.14 },
];

function CustomTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-card px-3 py-2 text-xs shadow-sm">
      <p className="metric-num mb-1 font-semibold text-foreground">{label}</p>
      {payload.map((entry) => (
        <div key={entry.dataKey} className="flex items-center justify-between gap-4 py-0.5">
          <span className="flex items-center gap-1.5 text-muted-foreground">
            <span className="h-2 w-2 rounded-[2px]" style={{ backgroundColor: entry.color }} />
            {entry.name}
          </span>
          <span className="metric-num font-medium text-foreground">{entry.value}</span>
        </div>
      ))}
    </div>
  );
}

export function TrendCard({ data, loading }) {
  const [hidden, setHidden] = useState({});

  const toggleSeries = (key) => {
    setHidden((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <Card className="h-full">
      <CardHeader className="flex flex-row items-center justify-between gap-2">
        <CardTitle>Trends</CardTitle>

        {data.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            {SERIES.map((s) => {
              const isHidden = Boolean(hidden[s.key]);
              return (
                <button
                  key={s.key}
                  type="button"
                  onClick={() => toggleSeries(s.key)}
                  aria-pressed={!isHidden}
                  className={`inline-flex items-center gap-1.5 rounded-[6px] border px-2 py-1 text-xs transition-opacity focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                    isHidden ? "border-border opacity-40" : "border-border bg-secondary/70"
                  }`}
                >
                  <span className="h-2 w-2 rounded-[2px]" style={{ backgroundColor: s.color }} />
                  {s.label}
                </button>
              );
            })}
          </div>
        )}
      </CardHeader>

      <CardContent>
        {loading ? (
          <Skeleton className="h-64 w-full" />
        ) : data.length === 0 ? (
          <div className="flex h-64 flex-col items-center justify-center rounded-lg border border-dashed border-border bg-[#FAF9F6] text-center">
            <TrendingUp className="mb-2 h-5 w-5 text-muted-foreground" aria-hidden="true" />
            <p className="text-sm text-muted-foreground">No trend data</p>
          </div>
        ) : (
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E8E6DD" vertical={false} />
                <XAxis
                  dataKey="period"
                  tick={{ fill: "#5E6158", fontSize: 11.5, fontFamily: "IBM Plex Mono, monospace" }}
                  axisLine={{ stroke: "#E1DFD6" }}
                  tickLine={false}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fill: "#5E6158", fontSize: 11.5, fontFamily: "IBM Plex Mono, monospace" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<CustomTooltip />} />
                {SERIES.map(
                  (s) =>
                    !hidden[s.key] && (
                      <Area
                        key={s.key}
                        type="monotone"
                        dataKey={s.key}
                        name={s.label}
                        stroke={s.color}
                        strokeWidth={2}
                        fill={s.color}
                        fillOpacity={s.fillOpacity}
                        dot={false}
                        activeDot={{ r: 4, strokeWidth: 0, fill: s.color }}
                      />
                    ),
                )}
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
