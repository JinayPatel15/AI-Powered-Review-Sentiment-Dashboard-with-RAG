import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Package, X } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";

function CustomTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return (
    <div className="rounded-lg border border-border bg-card px-3 py-2 text-xs shadow-sm">
      <p className="metric-num font-semibold text-foreground">{row.ProductId}</p>
      <p className="metric-num mt-0.5 text-[#465339]">{row.pct_positive.toFixed(1)}%</p>
    </div>
  );
}

export function ProductsCard({ data, loading, selectedProduct, onSelectProduct }) {
  const chartData = data.slice(0, 8);

  return (
    <Card className="h-full">
      <CardHeader className="flex flex-row items-center justify-between gap-2">
        <CardTitle>Products</CardTitle>
        {selectedProduct && (
          <button
            type="button"
            onClick={() => onSelectProduct("")}
            aria-label="Clear product filter"
            className="inline-flex items-center gap-1 rounded-[6px] border border-[#C47B63]/45 bg-[#C47B63]/10 px-2 py-0.5 text-xs font-medium text-[#8E4731] transition-colors hover:bg-[#C47B63]/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            Clear
            <X className="h-3 w-3" />
          </button>
        )}
      </CardHeader>

      <CardContent>
        {loading ? (
          <Skeleton className="h-60 w-full" />
        ) : chartData.length === 0 ? (
          <div className="flex h-60 flex-col items-center justify-center rounded-lg border border-dashed border-border bg-[#FAF9F6] text-center">
            <Package className="mb-2 h-5 w-5 text-muted-foreground" aria-hidden="true" />
            <p className="text-sm text-muted-foreground">No products</p>
          </div>
        ) : (
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={chartData}
                layout="vertical"
                margin={{ top: 4, right: 16, left: 4, bottom: 0 }}
              >
                <XAxis
                  type="number"
                  domain={[0, 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fill: "#5E6158", fontSize: 11, fontFamily: "IBM Plex Mono, monospace" }}
                  axisLine={{ stroke: "#E1DFD6" }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="ProductId"
                  width={54}
                  tick={{ fill: "#252822", fontSize: 12, fontFamily: "IBM Plex Mono, monospace" }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip content={<CustomTooltip />} cursor={{ fill: "#F2F0E9" }} />
                <Bar
                  dataKey="pct_positive"
                  radius={[0, 4, 4, 0]}
                  barSize={18}
                  cursor="pointer"
                  onClick={(entry) => {
                    if (entry?.ProductId) {
                      onSelectProduct(
                        selectedProduct === entry.ProductId ? "" : entry.ProductId,
                      );
                    }
                  }}
                >
                  {chartData.map((row) => {
                    const isSelected = selectedProduct === row.ProductId;
                    const dimmed = selectedProduct && !isSelected;
                    return (
                      <Cell
                        key={row.ProductId}
                        fill={isSelected ? "#C47B63" : "#647653"}
                        fillOpacity={dimmed ? 0.3 : 1}
                      />
                    );
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
