import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { PieChart as PieIcon } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";

const ITEMS = [
  { key: "positive", name: "Positive", color: "#647653" },
  { key: "neutral", name: "Neutral", color: "#8C8B82" },
  { key: "negative", name: "Negative", color: "#C47B63" },
];

export function SentimentSplitCard({ stats, loading }) {
  const counts = stats?.counts ?? { positive: 0, neutral: 0, negative: 0 };
  const totalAnalyzed = counts.positive + counts.neutral + counts.negative;
  const chartData = ITEMS.map((item) => ({ ...item, value: counts[item.key] })).filter(
    (item) => item.value > 0,
  );

  return (
    <Card className="h-full">
      <CardHeader>
        <CardTitle>Sentiment</CardTitle>
      </CardHeader>

      <CardContent>
        {loading ? (
          <Skeleton className="h-60 w-full" />
        ) : totalAnalyzed === 0 ? (
          <div className="flex h-60 flex-col items-center justify-center rounded-lg border border-dashed border-border bg-[#FAF9F6] text-center">
            <PieIcon className="mb-2 h-5 w-5 text-muted-foreground" aria-hidden="true" />
            <p className="text-sm text-muted-foreground">No data</p>
          </div>
        ) : (
          <div className="flex flex-col items-center">
            <div className="relative h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={chartData}
                    dataKey="value"
                    nameKey="name"
                    innerRadius={62}
                    outerRadius={86}
                    paddingAngle={2}
                    stroke="#FFFFFF"
                    strokeWidth={2}
                  >
                    {chartData.map((entry) => (
                      <Cell key={entry.key} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      background: "#FFFFFF",
                      border: "1px solid #E1DFD6",
                      borderRadius: "8px",
                      fontSize: "12px",
                      fontFamily: "IBM Plex Mono, monospace",
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>

              <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
                <span className="metric-num text-2xl font-semibold text-foreground">
                  {totalAnalyzed.toLocaleString()}
                </span>
              </div>
            </div>

            <div className="mt-2 grid w-full grid-cols-3 gap-2 text-center">
              {ITEMS.map((item) => (
                <div key={item.key} className="rounded-lg border border-border bg-[#FAF9F6] px-2 py-1.5">
                  <div className="flex items-center justify-center gap-1.5 text-[11px] text-muted-foreground">
                    <span className="h-2 w-2 rounded-[2px]" style={{ backgroundColor: item.color }} />
                    {item.name}
                  </div>
                  <div className="metric-num mt-0.5 text-sm font-semibold text-foreground">
                    {counts[item.key].toLocaleString()}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
