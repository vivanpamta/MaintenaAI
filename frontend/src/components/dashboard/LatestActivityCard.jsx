import { ArrowRight, History } from "lucide-react";
import { Link } from "react-router-dom";
import { formatDateTime, formatPercent } from "../../utils/formatters";
import {
  Button,
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
  EmptyState,
  StatusBadge,
} from "../ui";

export function LatestActivityCard({ latestPredictions, latestTimestamp }) {
  const items = latestPredictions?.items || [];

  return (
    <Card className="flex flex-col">
      <CardHeader>
        <div>
          <CardTitle>Latest Activity</CardTitle>
          <CardDescription>
            {latestTimestamp
              ? `Most recent prediction: ${formatDateTime(latestTimestamp)}`
              : "No predictions recorded yet"}
          </CardDescription>
        </div>
        <Link to="/history">
          <Button variant="outline" size="sm">
            History
            <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
          </Button>
        </Link>
      </CardHeader>

      <CardContent className="flex-1">
        {items.length === 0 ? (
          <EmptyState
            icon={History}
            title="No prediction history yet"
            description="Run your first prediction to start tracking machine risk events."
            action={
              <Link to="/predict">
                <Button variant="primary" size="sm">
                  New Prediction
                </Button>
              </Link>
            }
          />
        ) : (
          <ul className="divide-y divide-slate-100">
            {items.map((item) => {
              const isFailure = item.predicted_label === 1;
              return (
                <li
                  key={item.id}
                  className="py-3 first:pt-0 last:pb-0 flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <p className="text-sm font-medium text-slate-900 truncate">
                      {item.machine_code
                        ? `${item.machine_code}${item.machine_name ? ` — ${item.machine_name}` : ""}`
                        : `Ad-hoc Machine (Type ${item.machine_type})`}
                    </p>
                    <p className="text-xs text-slate-500 mt-0.5 truncate">
                      {formatDateTime(item.predicted_at)} · Prob:{" "}
                      <span className="font-medium text-slate-700 tabular-nums">
                        {formatPercent(item.failure_probability, 1)}
                      </span>
                    </p>
                  </div>
                  <StatusBadge variant={isFailure ? "failure" : "healthy"}>
                    {item.prediction}
                  </StatusBadge>
                </li>
              );
            })}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}
