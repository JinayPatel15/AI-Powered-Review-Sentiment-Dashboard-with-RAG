import { BarChart3 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { USE_MOCK } from "@/lib/api";

const ALL_PRODUCTS_VALUE = "__all__";

export function TopBar({ products = [], selectedProduct, onProductChange }) {
  const selectValue = selectedProduct || ALL_PRODUCTS_VALUE;

  return (
    <header className="sticky top-0 z-40 border-b border-border bg-card">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
        <div className="flex min-w-0 items-center gap-2.5">
          <div
            className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#647653] text-white"
            aria-hidden="true"
          >
            <BarChart3 className="h-4 w-4" />
          </div>
          <span className="truncate font-heading text-[15px] font-bold tracking-tight text-foreground">
            ReviewPulse
          </span>
          {USE_MOCK && <Badge variant="outline">Demo</Badge>}
        </div>

        <div className="w-[150px] sm:w-[176px]">
          <Select
            value={selectValue}
            onValueChange={(value) =>
              onProductChange(value === ALL_PRODUCTS_VALUE ? "" : value)
            }
          >
            <SelectTrigger aria-label="Filter by product">
              <SelectValue placeholder="All products" />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={ALL_PRODUCTS_VALUE}>All products</SelectItem>
              {products.map((productId) => (
                <SelectItem key={productId} value={productId}>
                  {productId}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
      </div>
    </header>
  );
}
