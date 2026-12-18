import { BarChart3 } from "lucide-react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatShortDate } from "../../utils/formatters";
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  ErrorState,
  LoadingState,
} from "../ui";

const RANGE_OPTIONS = [
  { label: "7D", days: 7 },
  { label: "14D", days: 14 },
  { label: "30D", days: 30 },
];

export function PredictionTrendsChart({
  trends,
  days,
  onChangeDays,
  loading,
  error,
  onRetry,
}) {
  const items = trends?.items || [];
  const hasAnyPredictions = items.some((item) => item.total_predictions > 0);
  const chartData = items.map((item) => ({
    ...item,
    shortDate: formatShortDate(item.date),
  }));

  return (
    <Card>
      <CardHeader>
        <div>
          <CardTitle>Prediction Trends</CardTitle>
          <CardDescription>
            Daily predicted healthy vs. failure outcomes ({days}-day window)
          </CardDescription>
        </div>
        <div className="inline-flex items-center rounded-lg bg-slate-100 p-1 border border-slate-200">
          {RANGE_OPTIONS.map((option) => {
            const active = days === option.days;
            return (
              <button
                key={option.days}
                type="button"
                onClick={() => onChangeDays(option.days)}
                disabled={loading && active}
                className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                  active
                    ? "bg-white text-slate-900 shadow-2xs border border-slate-200/80"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {option.label}
              </button>
            );
          })}
        </div>
      </CardHeader>

      <CardContent>
        {loading ? (
          <LoadingState message={`Loading ${days}-day trend...`} />
        ) : error ? (
          <ErrorState title="Could not load prediction trends" message={error} onRetry={onRetry} />
        ) : !hasAnyPredictions ? (
          <EmptyState
            icon={BarChart3}
            title="No predictions in this date range"
            description={`No prediction history has been recorded over the selected ${days}-day window.`}
            action={
              <Link to="/predict">
                <Button variant="outline" size="sm">
                  Run a Prediction
                </Button>
              </Link>
            }
          />
        ) : (
          <div className="w-full h-72 min-w-0">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis
                  dataKey="shortDate"
                  tick={{ fill: "#64748b", fontSize: 11 }}
                  tickLine={false}
                  axisLine={{ stroke: "#cbd5e1" }}
                  minTickGap={16}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fill: "#64748b", fontSize: 11 }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#ffffff",
                    borderColor: "#e2e8f0",
                    borderRadius: "0.5rem",
                    fontSize: "12px",
                    boxShadow: "0 4px 6px -1px rgb(0 0 0 / 0.07)",
                  }}
                  labelFormatter={(label, payload) => payload?.[0]?.payload?.date || label}
                />
                <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
                <Bar
                  dataKey="predicted_healthy"
                  name="Predicted Healthy"
                  stackId="a"
                  fill="#10b981"
                  radius={[0, 0, 0, 0]}
                />
                <Bar
                  dataKey="predicted_failures"
                  name="Predicted Failures"
                  stackId="a"
                  fill="#f43f5e"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
